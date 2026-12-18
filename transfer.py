# -*- coding: utf-8 -*-
"""
@File : transfer.py
@Time : 2026-12-04
@Desc : 按冻结模型身份执行连续气象回放、目标站点故障隔离及原子分批提交。
@Notice : 既有天地窥奥CUDA环境；不安装依赖，不覆盖历史数据与权重。
"""
from collections import defaultdict
from contextlib import ExitStack
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import torch
from tqdm import tqdm
import config as cfg
from data import ProtocolError,target_basin,static_transform,quality_function
from models import trace_columns,LegacyModel,digest
from train import pack,atomic,publish,signature
from interventions import scores
from gpu_bench import CONSERVATION_BLOCK_INTERVAL, assert_conservation, conservation, conservation_terms


def tensors(assets,basins,scaler,device):
    midpoint=np.mean(assets.bounds,axis=1)[None].repeat(len(basins),axis=0)
    x,s,f,c=pack(assets,basins,scaler,midpoint,device)
    return x,s,f,c[:,-1]


def storage_state(model,state):
    return state[2:] if model.kind=='HydroMoE' else state[1]


def state_cpu(state):
    if state is None: return None
    if torch.is_tensor(state): return state.detach().double().cpu()
    return tuple(state_cpu(v) for v in state)


def legal_initial(model,x,s,f,cover,theta):
    with torch.no_grad(): _,_,state=model(x[:,:1],s,f[:,:1],cover,theta=theta)
    if model.kind=='LSTM': return None
    stores=(theta[:,0]*0+10,theta[:,13]*cover*.5,theta[:,0]*.5,
            theta[:,0]*0+5,theta[:,0]*0+100,theta[:,0]*0+100)
    if model.kind=='HydroMoE': return (*[torch.zeros_like(v) for v in state[:2]],*stores)
    return (None,stores)


def bind_legacy_parameters(model,basins,source,scaler):
    if not isinstance(model,LegacyModel): return
    if all(b.station in model.assets.parameters.index for b in basins):
        model.fixed_theta=torch.tensor(model.assets.parameters.loc[[b.station for b in basins]].to_numpy().copy(),dtype=torch.float64)
        return
    ids=model.assets.cohort
    # 旧模型只用原1599源站及其合法CMA-ES参数；目标不进行任何拟合。
    lookup={b.station:b for b in source}
    raw=static_transform(model.assets,[lookup[s].static if s in lookup else model.assets.legacy_static_by_id[s] for s in ids])
    target=static_transform(model.assets,[b.static for b in basins])
    m=raw.mean(0);sd=np.maximum(raw.std(0),1e-6)
    from scipy.spatial import cKDTree
    donor=cKDTree((raw-m)/sd).query((target-m)/sd,k=1)[1]
    values=model.assets.parameters.loc[[ids[i] for i in donor]].to_numpy()
    for i,b in enumerate(basins):
        if b.station in model.assets.parameters.index: values[i]=model.assets.parameters.loc[b.station].to_numpy()
    model.fixed_theta=torch.as_tensor(values,dtype=torch.float64)


@torch.no_grad()
def infer_batch(model,basins,scaler,folder,windows,metadata,representative_ids=(),intervention='dynamic',
                save_daily=True):
    device=next(model.parameters(),torch.empty(0,device='cuda')).device
    x,s,f,cover=tensors(model.assets,basins,scaler,device)
    if any(not np.array_equal(b.dates,basins[0].dates) for b in basins): raise ProtocolError('批量气象轴不同')
    model.eval()
    replay_role = 'migration' if save_daily else 'intervention'
    scans = getattr(model,'_execution_scans',{})
    simulate = scans.get(replay_role,model._eager_forward if getattr(model,'execution_frozen',False) else model)
    s=model.encode_static(s)
    theta=model.theta(s)
    if model.kind!='LSTM':
        lower,upper=torch.as_tensor(model.assets.bounds.T,device=device,dtype=torch.float64)
        # 饱和的对数参数经 exp(log(边界)) 可能偏出几个双精度尾数单位。
        eps=8*torch.finfo(theta.dtype).eps
        if (not torch.isfinite(theta).all() or torch.any(theta<lower-eps*lower.abs())
                or torch.any(theta>upper+eps*upper.abs())):
            raise ProtocolError('C级：非法物理参数')
        theta=theta.clamp(min=lower,max=upper)
    start,end=windows[0]['test_start'],windows[0]['test_end']
    first=int(np.searchsorted(basins[0].dates,np.datetime64(start)))
    if any(w['test_start']!=start or w['test_end']!=end for w in windows): raise ProtocolError('同批评价窗口不同')
    if first<=0: raise ProtocolError('评价缺少前置气象')
    folder.mkdir(parents=True,exist_ok=True)
    state=None;predictions=[]
    columns=trace_columns(model)
    absolute=torch.zeros(len(basins),dtype=torch.float64,device=device)
    signed=absolute.clone();daily=absolute.clone()
    invalid=torch.zeros((),dtype=torch.bool,device=device)
    pending=0
    flux_sum=None;evaluation_sum=None;warm_snapshot=None
    with ExitStack() as stack:
        writers={}
        for i,b in enumerate(basins):
            keep=save_daily or b.station in representative_ids
            if keep:
                path=folder/f'{b.station}.parquet'
                temp=stack.enter_context(atomic(path))
                writers[i]=[temp,None]
        # 在评价边界精确切块，保存预热末态；不读取未来气象构建初态。
        breaks=sorted(set([0,first,len(basins[0].dates),*range(0,len(basins[0].dates),cfg.INFERENCE_CHUNK)]))
        for left,right in zip(breaks[:-1],breaks[1:]):
            pred,trace,state=simulate(x[:,left:right],s,f[:,left:right],cover,state,model.kind!='LSTM',theta)
            if model.kind!='LSTM':
                residual,bad=conservation_terms(model,f[:,left:right],pred,trace)
                magnitude=residual.abs()
                invalid|=bad
                absolute+=magnitude.sum(1);signed+=residual.sum(1);daily=torch.maximum(daily,magnitude.max(1).values)
                pending+=1
                if pending>=CONSERVATION_BLOCK_INTERVAL or right==first:
                    assert_conservation(invalid,daily,absolute)
                    pending=0
                if flux_sum is None: flux_sum=torch.zeros((len(basins),trace.shape[-1]),dtype=torch.float64,device=device)
                flux_sum+=trace.sum(1)
                if right > first:
                    valid_trace = trace[:, max(first-left, 0):]
                    contributions = valid_trace.sum(1)
                    evaluation_sum = contributions if evaluation_sum is None else evaluation_sum + contributions
            if right==first:
                warm_snapshot=dict(state=state_cpu(state),theta=state_cpu(theta),date=str(basins[0].dates[first-1]),
                                   cumulative_absolute=absolute.cpu().clone(),cumulative_signed=signed.cpu().clone())
            if right>first: predictions.append(pred[:,max(first-left,0):].double().cpu().numpy())
            active = [i for i in writers if right>first or basins[i].station in representative_ids]
            if active:
                # 每块仅传输一次已到写出窗口的诊断，正式评分仍使用原精度预测。
                index = torch.as_tensor(active,device=device)
                out_pred = pred.index_select(0,index).float().cpu().numpy()
                out_trace = trace.index_select(0,index).float().cpu().numpy() if trace is not None else None
            for position,i in enumerate(active):
                b=basins[i]
                offset=left if b.station in representative_ids else max(left,first)
                if offset>=right: continue
                local=slice(offset-left,right-left)
                data={'station_id':np.repeat(b.station,right-offset),'date':b.dates[offset:right],
                      'observation':b.q[offset:right],'prediction':out_pred[position,local],
                      'evaluation_mask':b.dates[offset:right]>=np.datetime64(start),
                      'model':np.repeat(model.name,right-offset),'intervention':np.repeat(intervention,right-offset)}
                if trace is not None:
                    values=out_trace[position,local]
                    data.update({name:values[:,j] for j,name in enumerate(columns)})
                    if model.kind=='HydroMoE':
                        data.update({f'F{k+1}_physical_weight':1-values[:,15+k] for k in range(7)})
                data['date']=data['date'].astype('datetime64[s]')
                for column in ('station_id','model','intervention'):
                    data[column]=pa.array(data[column],type=pa.large_string())
                table=pa.table(data)
                if writers[i][1] is None:
                    writers[i][1]=pq.ParquetWriter(writers[i][0],table.schema,compression='zstd',compression_level=3)
                    stack.callback(writers[i][1].close)
                writers[i][1].write_table(table)
        if pending:
            assert_conservation(invalid,daily,absolute)
        prediction=np.concatenate(predictions,axis=1)
    rows=[]
    daily,absolute,signed=torch.stack((daily,absolute,signed)).cpu().unbind()
    if flux_sum is not None:
        flux_sum = flux_sum.cpu()
    parameter_values = theta.detach().cpu().numpy() if theta is not None and model.kind != 'LSTM' else None
    evaluation_means = (evaluation_sum / prediction.shape[1]).cpu().numpy() if evaluation_sum is not None else None
    for i,b in enumerate(basins):
        metrics=scores(b.q[first:],prediction[i])
        reasons={key:'undefined_denominator_or_insufficient_valid_data' for key,value in metrics.items()
                 if isinstance(value,(int,float,np.number)) and not np.isfinite(value)}
        row=dict(station_id=b.station,model=model.name,intervention=intervention,test_start=start,test_end=end,
                 **metadata[i],**metrics,undefined_reasons=json.dumps(reasons,ensure_ascii=False),
                 balance_daily=float(daily[i]),balance_cumulative_absolute=float(absolute[i]),
                 balance_cumulative_signed=float(signed[i]),numerical_grade='B' if b.station in getattr(model, 'sensitive_stations', ()) else 'A')
        cv=float(np.std(b.q[first:])/max(np.mean(b.q[first:]),1e-12))
        aridity=float(b.static[-9])
        row.update(runoff_cv=cv,aridity_index=aridity,
                   cv_group='low' if cv<1 else 'moderate' if cv<2 else 'high',
                   aridity_group='humid' if aridity<1 else 'semiarid' if aridity<2 else 'arid')
        if flux_sum is not None:
            row.update({name+'_history_sum':float(flux_sum[i,j]) for j,name in enumerate(columns)})
        if parameter_values is not None:
            row.update({f'theta_{name}': float(value) for name,value in zip(model.assets.names,parameter_values[i])})
        if evaluation_means is not None:
            row.update({name+'_evaluation_mean':float(value) for name,value in zip(columns,evaluation_means[i])})
            if model.kind == 'HydroMoE':
                row.update({f'F{k+1}_physical_weight_evaluation_mean': float(1-evaluation_means[i,15+k]) for k in range(7)})
        rows.append(row)
    # FP64快照保留完整批量循环状态、站点序及权重身份，禁止从float32轨迹反算守恒。
    snapshot=dict(station_ids=[b.station for b in basins],model=model.name,intervention=intervention,
                  weather_start=str(basins[0].dates[0]),weather_end=str(basins[0].dates[-1]),
                  warmup=warm_snapshot,final_state=state_cpu(state),theta=state_cpu(theta),
                  cumulative_absolute=absolute.cpu(),cumulative_signed=signed.cpu(),daily_max=daily.cpu(),
                  weight_identity=getattr(model,'weight_identity','engineering_untrained_or_legacy_replay'),
                  state_identity=signature([model.name,intervention,scaler,windows]))
    publish(folder/f'states_{signature(snapshot["station_ids"])[:16]}_fp64.pt',snapshot)
    return rows


def run_collection(model, store, windows, scaler, folder, source, representative_ids=(),
                   intervention='dynamic', save_daily=True, weather_store=None):
    groups = defaultdict(list)
    failures, results = [], []
    folder.mkdir(parents=True, exist_ok=True)
    job = folder / f'{model.name}_{intervention}_state.json'
    weight_key = getattr(model, 'weight_identity', None)
    if not weight_key:
        raise ProtocolError(f'{model.name} 缺少冻结权重身份')
    for sid, w in windows.iterrows():
        begin = w.get('weather_start', cfg.COMMON_HISTORY[0])
        if pd.isna(begin):
            begin = cfg.COMMON_HISTORY[0]
        groups[(str(begin), w.test_start, w.test_end)].append(sid)
    batch_field = 'migration_batch' if save_daily else 'intervention_batch'
    fixed_lstm = model.kind == 'LSTM' and not save_daily and not isinstance(model, LegacyModel)
    batch_size = cfg.LSTM_REPLAY_BATCH if fixed_lstm else getattr(model, batch_field, cfg.INFERENCE_BATCH)
    run_key = signature([model.name, intervention, weight_key, scaler, store.audit(),
                         weather_store.audit() if weather_store is not None else None,
                         windows.to_dict('index'), sorted(representative_ids), save_daily, batch_field, batch_size,
                         getattr(model,'execution_identity',None)])

    def infer_group(basins, wins, meta, dest):
        try:
            bind_legacy_parameters(model, basins, source, scaler)
            return infer_batch(model, basins, scaler, dest, wins, meta,
                              representative_ids, intervention, save_daily)
        except (ProtocolError, RuntimeError, ValueError, OSError) as exc:
            reason = str(exc)
        if len(basins) == 1:
            failures.append(dict(station_id=basins[0].station, reason=reason, grade='C'))
            return []
        torch.cuda.empty_cache()
        middle = len(basins) // 2
        return (infer_group(basins[:middle], wins[:middle], meta[:middle], dest / 'left')
                + infer_group(basins[middle:], wins[middle:], meta[middle:], dest / 'right'))

    publish(job, dict(status='Running', model=model.name, intervention=intervention,
                      signature=run_key, candidates=len(windows), completed=0, batch_field=batch_field, batch=batch_size))
    with tqdm(total=len(windows), desc=f'{model.name} {intervention}', unit='station', mininterval=5) as progress:
        for ids in groups.values():
            for left in range(0, len(ids), batch_size):
                group = ids[left:left + batch_size]
                batch_key = signature([run_key, group])[:16]
                dest = folder / model.name / intervention / batch_key
                committed = dest / 'done.json'
                old = json.loads(committed.read_text(encoding='utf-8')) if committed.exists() else None
                if old and old['signature'] == run_key and all(
                        (dest / p).is_file() and digest(dest / p) == value for p, value in old['files'].items()):
                    results.extend(old['metrics'])
                    failures.extend(old['failures'])
                else:
                    basins, meta, wins = [], [], []
                    fail_start = len(failures)
                    for sid in group:
                        try:
                            b, m = target_basin(store, sid, windows.loc[sid], model.assets, weather_store)
                            basins.append(b)
                            meta.append(m | {'window_type': windows.loc[sid].get('window_type', 'paired-window')})
                            wins.append(windows.loc[sid].to_dict())
                        except (ProtocolError, ValueError, OSError) as exc:
                            failures.append(dict(station_id=sid, reason=str(exc), grade='C_INPUT'))
                    rows = infer_group(basins, wins, meta, dest) if basins else []
                    publish(committed, dict(signature=run_key, metrics=rows, failures=failures[fail_start:],
                            files={str(p.relative_to(dest)): digest(p) for p in dest.rglob('*')
                                   if p.suffix in ('.pt', '.parquet')}))
                    results.extend(rows)
                frame = pd.DataFrame(results)
                nse = frame['NSE'].dropna() if 'NSE' in frame else pd.Series(dtype=float)
                progress.set_postfix(valid=len(results), NSE=f'{nse.median():.4f}',
                                     KGE=f'{frame.KGE.median():.4f}' if 'KGE' in frame else 'NA',
                                     positive=f'{(nse > 0).mean():.1%}', abnormal=len(failures),
                                     status='Running', refresh=False)
                progress.update(len(group))
    publish(folder / f'{model.name}_{intervention}_metrics.csv', results)
    publish(folder / f'{model.name}_{intervention}_quarantine.json', failures)
    publish(job, dict(status='Done', model=model.name, intervention=intervention, signature=run_key,
                      completed=len(windows), candidates=len(windows), valid=len(results), abnormal=len(failures),
                      batch_field=batch_field, batch=batch_size))
    return pd.DataFrame(results)


@torch.no_grad()
def warmup_acceptance(model,basins,scaler,folder,source):
    """源内15站的5/10年与长期真实气象工程检查，双合法初态，不按NSE挑预热。"""
    folder.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda')
    rows=[];reference=None
    evaluation = cfg.VALIDATION if cfg.RUN_MODE == 'development' else cfg.PRIMARY
    for horizon in ('long', 5):
        first=np.datetime64(evaluation[0])
        start=cfg.COMMON_HISTORY[0] if horizon=='long' else str((pd.Timestamp(evaluation[0])-pd.DateOffset(years=horizon)).date())
        clipped=[]
        from data import Basin
        for b in basins:
            take=b.dates>=np.datetime64(start)
            clipped.append(Basin(b.station,b.dates[take],b.x[take],b.q[take],b.static,b.cover))
        bind_legacy_parameters(model,clipped,source,scaler)
        x,s,f,c=tensors(model.assets,clipped,scaler,device)
        s=model.encode_static(s);theta=model.theta(s)
        histories=[]
        for init in ('zero','legal_nonzero'):
            state=None if init=='zero' else legal_initial(model,x,s,f,c,theta)
            cut=int(np.searchsorted(clipped[0].dates,first))
            predictions=[];previous=None;tail=[];absolute=torch.zeros(len(clipped),device=device,dtype=torch.float64)
            cumulative=None
            for left in range(0,len(clipped[0].dates),cfg.INFERENCE_CHUNK):
                right=min(left+cfg.INFERENCE_CHUNK,len(clipped[0].dates))
                # 在评价起点拆开，精确保留预热末态。
                for a,z in zip(sorted(set([left,right]+([cut] if left<cut<right else [])))[:-1],sorted(set([left,right]+([cut] if left<cut<right else [])))[1:]):
                    pred,trace,state=model(x[:,a:z],s,f[:,a:z],c,state,model.kind!='LSTM',theta)
                    if trace is not None:
                        conservation(model,f[:,a:z],pred,trace)
                        residual=f[:,a:z,0]-pred-trace[:,:,13]-trace[:,:,14] if model.kind=='HydroMoE' else trace[:,:,-1]
                        absolute+=residual.abs().sum(1)
                        cumulative=trace.double().sum(1) if cumulative is None else cumulative+trace.double().sum(1)
                        if z<=cut: tail.append(torch.stack(storage_state(model,state),-1).cpu().numpy());tail=tail[-8:]
                    if z==cut: previous=state_cpu(state)
                    if z>cut: predictions.append(pred[:,max(cut-a,0):].cpu().double().numpy())
            if torch.any(absolute>cfg.BALANCE_CUMULATIVE_MM): raise ProtocolError('长期预热累计绝对守恒失败')
            prediction=np.concatenate(predictions,1)
            histories.append((prediction,previous,tail))
            publish(folder/f'{model.name}_{horizon}_{init}_fp64.pt',dict(stations=[b.station for b in basins],
                    warmup_end_state=previous,theta=theta.cpu(),tail_states=tail,flux_sum=cumulative.cpu() if cumulative is not None else None,
                    cumulative_absolute=absolute.cpu(),start=start,end=evaluation[0]))
        if reference is None: reference=histories[0][0]
        for i,b in enumerate(clipped):
            cut=int(np.searchsorted(b.dates,first));p0,p1=histories[0][0][i],histories[1][0][i]
            scale=max(float(np.mean(abs(p0))),1.)
            sensitivity=float(np.max(abs(p1-p0)))
            state_difference=0.
            if model.kind!='LSTM':
                a=storage_state(model,histories[0][1]);z=storage_state(model,histories[1][1])
                state_difference=max(float(abs(aa[i]-zz[i])) for aa,zz in zip(a,z))
            grade='B' if sensitivity>1e-4*scale or state_difference>1e-3 else 'A'
            row=dict(station_id=b.station,model=model.name,horizon=horizon,grade=grade,
                     initial_state_prediction_sensitivity=sensitivity,initial_state_storage_sensitivity=state_difference,
                     prediction_delta_from_long=float(np.max(abs(p0-reference[i]))),**scores(b.q[cut:],p0))
            rows.append(row)
    publish(folder/f'{model.name}_warmup_engineering.csv',rows)
    model.sensitive_stations = {r['station_id'] for r in rows if r['horizon']=='long' and r['grade']=='B'}
    return rows


@torch.no_grad()
def historical_replay(assets,source,folder,device):
    # 原尺度静态输入保持原训练期；连续1986起点重现归档五年测试预测。
    rows=[]
    selected=[b for b in source if b.station in assets.cohort][:3]
    for kind in ('LSTM','C77','C70','HydroMoE'):
        if kind in assets.errors:
            rows.append(dict(model=kind, match=False, reason=assets.errors[kind]))
            continue
        try:
            model=LegacyModel(assets,kind,device)
            model.eval()
            scaler=None if kind=='C77' else assets.scales[kind]
            bind_legacy_parameters(model,selected,source,scaler)
            x,s,f,c=tensors(assets,selected,scaler,device);theta=model.theta(s)
            carry=None;pred=[];cut=int(np.searchsorted(selected[0].dates,np.datetime64(cfg.PRIMARY[0])))
            for a in range(0,len(selected[0].dates),cfg.INFERENCE_CHUNK):
                z=min(a+cfg.INFERENCE_CHUNK,len(selected[0].dates))
                q,_,carry=model(x[:,a:z],s,f[:,a:z],c,carry,False,theta)
                if z>cut: pred.append(q[:,max(cut-a,0):].cpu().double().numpy())
            predictions=np.concatenate(pred,1)
            path=assets.reference[kind];dataset=ds.dataset(path)
            sid=next(k for k in ('Station_ID','station_id') if k in dataset.schema.names)
            date=next(k for k in ('Date','date') if k in dataset.schema.names)
            out=next(k for k in ('Q_pred','q_pred','q_total','Q_pred_mm_day') if k in dataset.schema.names)
            frame=dataset.to_table(columns=[sid,date,out],filter=ds.field(sid).isin([b.station for b in selected])).to_pandas()
            current = []
            for i,b in enumerate(selected):
                r=frame.loc[frame[sid].eq(b.station)].sort_values(date)
                if not np.array_equal(r[date].to_numpy(dtype='datetime64[D]'),b.dates[cut:]): raise ProtocolError('历史复现日期不符')
                delta=float(abs(predictions[i]-r[out].to_numpy()).max())
                rmse=float(np.sqrt(np.mean((predictions[i]-r[out].to_numpy())**2)))
                match=delta<.01 and rmse<.001
                current.append(dict(model=kind,station_id=b.station,max_abs=delta,rmse=rmse,match=match))

            all_match = all(row['match'] for row in current)
            rows.extend(row | {'match': all_match} for row in current)
        except (ProtocolError, OSError, RuntimeError, ValueError, StopIteration) as error:
            rows.append(dict(model=kind,match=False,reason=str(error)))
    publish(folder/'historical_reproduction.csv',rows)
    return rows


def china_windows(store, folder):
    result, quarantine = [], []
    for sid in store.index:
        try:
            frame = store.read(sid, columns=[*store.assets.dynamics, 'Runoff'])
            axis = frame.Date.to_numpy(dtype='datetime64[D]')
            runoff = frame.Runoff.to_numpy()
            valid = np.isfinite(runoff) & (runoff >= 0)
            weather = np.isfinite(frame.loc[:, store.assets.dynamics].to_numpy()).all(1)
            ends = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
            choice = None
            for left, right in ends:
                for start in range(max(left, cfg.WARMUP_DAYS), right):
                    end = pd.Timestamp(axis[start]) + pd.DateOffset(years=5) - pd.Timedelta(days=1)
                    stop = int(np.searchsorted(axis, end.to_datetime64(), side='right'))
                    if stop > right or stop-start < 1825:
                        break
                    pre = start-cfg.WARMUP_DAYS
                    if str(axis[stop-1]) != str(end.date()) or not weather[pre:stop].all():
                        continue
                    if not np.all(np.diff(axis[pre:stop]) == np.timedelta64(1,'D')):
                        continue
                    qc = quality_function()(axis[start:stop], runoff[start:stop])
                    if not qc['exclude_zero_fraction'] and not qc['exclude_long_low']:
                        choice = dict(station_id=sid, test_start=str(axis[start]), test_end=str(axis[stop-1]),
                                      window_type='china-five-year')
                        break
                if choice:
                    break
            if choice is None:
                raise ProtocolError('无连续五年合法径流和气象及至少365天真实前置气象')
            result.append(choice)
        except (ValueError, ProtocolError) as error:
            quarantine.append(dict(station_id=sid, reason=str(error)))
    publish(folder/'china_window_candidates.csv', result)
    publish(folder/'china_window_quarantine.json', quarantine)
    return pd.DataFrame(result).set_index('station_id') if result else pd.DataFrame()
