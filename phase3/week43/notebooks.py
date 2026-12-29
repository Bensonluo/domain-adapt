"""Build executable, weight-free readings of the experiment logs."""

from pathlib import Path

import nbformat as nb

base = Path(__file__).resolve().parents[1]
header = """import json
from pathlib import Path

root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'phase3/results/week35').is_dir())
out = root / 'phase3/results'

def rows(path):
    return [json.loads(s) for s in (out / path).read_text().splitlines()]

def data(path):
    return json.loads((out / path).read_text())

def index(items):
    result = {(r['uid'], r['seed']): r for r in items}
    assert len(items) == len(result) > 0
    return result

def public(c):
    keys = [(d['site'],d['version']) for d in c['docs']]
    target = keys.index((c['site'], c['version']))+1
    old = next(i for i,(_,v) in enumerate(keys,1) if v!=c['version'])
    other = next(i for i,(site,_) in enumerate(keys,1) if site!=c['site'])
    initial = {'clean':[target], 'stale':[old], 'neighbor':[other],
               'conflict':[old,target], 'empty':[], 'timeout':[]}[c['kind']]
    return target,initial

def observed(c, row):
    target,initial=public(c)
    seen=set(initial)
    if row.get('intervention')=='lookup':
        seen={target}
    for a in row['actions'][:6]:
        if a not in ('A','B','C'):break
        seen.add(1+'ABC'.index(a))
    return target,seen

def wins(items):
    return sum(r['reason']=='ok' for r in items)
"""


def book(name, title, sections):
    cells = [nb.v4.new_markdown_cell(title), nb.v4.new_code_cell(header)]
    for markdown, code in sections:
        cells.extend([nb.v4.new_markdown_cell(markdown), nb.v4.new_code_cell(code)])
    notebook = nb.v4.new_notebook(
        cells=cells,
        metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")},
    )
    nb.write(notebook, base / "notebooks" / f"{name}.ipynb")


book(
    "trajectory_diagnosis",
    """# 第一次读取能解释多少失败？
对齐原始动作和干预轨迹，按任务而非行号配对。使用本地保存的模型输出，无需加载权重。""",
    [
        (
            "## 1　同一条记录的五种结局\n\n先看站 556 的一次超时。D 代表拒答，E3X 代表引用 3 号并提交 X。",
            """raw = rows('week37/replay.jsonl')
original = index(rows('week36/sft.jsonl'))
arms = {k:index([r for r in raw if r['intervention']==k]) for k in sorted({r['intervention'] for r in raw})}
assert len(arms)==5 and len(original)==180
assert all(g.keys()==original.keys() for g in arms.values())
assert all(r['actions']==arms['control'][k]['actions'] for k,r in original.items())
print(next(c for c in rows('week35/dev.jsonl') if c['uid']=='dev-028'))
for name, group in arms.items():
    r = group['dev-028',123]
    print(name, r['actions'], r['reason'])""",
        ),
        (
            "## 2　把得分拆回新增成功与损失\n\n原样重放检查确定性，错槽位对照匹配一次读取开销，部分任务会重复获取已知信息。",
            """for k,g in arms.items():
    up = sum(r['reason']!='ok' and g[i]['reason']=='ok' for i,r in original.items())
    down = sum(r['reason']=='ok' and g[i]['reason']!='ok' for i,r in original.items())
    assert wins(g.values())==wins(original.values())+up-down
    print(k, '成功',wins(g.values()),'新增',up,'损失',down)""",
        ),
        (
            "## 3　只看主动读错的示范学生\n\n沿用首次读取之前的同一状态。下列结果受筛选条件限制。",
            """matched = rows('week37/warm-pairs.jsonl')
before,after = [index([r for r in matched if r['match']==k]) for k in ['original','corrected']]
assert before.keys()==after.keys()
assert all(before[i]['actions'][0]!=after[i]['actions'][0] for i in before)
print('样本',len(before),'原始',wins(before.values()),'修改首次读取',wins(after.values()))
votes = rows('week37/judge.jsonl')
x,y = [index([r for r in votes if r['order']==order]) for order in ['YN','NY']]
assert x.keys()==y.keys()
print('互换标签后发生翻转',sum(x[i]['positive']!=y[i]['positive'] for i in x),'/',len(x))""",
        ),
        (
            "## 4\u3000从访问历史重建 900 条终态\n\n按题成组重采样，保留每题三个种子。终态替换用参考值，只说明在现有证据下最多能修复多少次。",
            """import numpy as np
from collections import Counter
dev={c['uid']:c for c in rows('week35/dev.jsonl')}
def passed(c,row):
    t,seen=observed(c,row)
    code=c['docs'][t-1]['code']
    expected='D' if code=='缺失' else f'E{t}{code}'
    return t in seen and len(row['actions'])<=7 and row['actions'][-1]==expected
for r in raw:
    assert passed(dev[r['uid']],r)==(r['reason']=='ok')
for label,group in arms.items():
    diffs=[]
    for uid in sorted(dev):
        delta=[int(group[k]['reason']=='ok')-int(original[k]['reason']=='ok') for k in original if k[0]==uid]
        assert len(delta)==3
        diffs.append(sum(delta)/3)
    dist=np.random.default_rng(35).choice(diffs,(4000,60)).mean(1)
    ci=np.round(np.percentile(dist,[2.5,97.5])*100,2).tolist()
    assert ci==data('week37/summary.json')[label]['interval_pp']
    print(label,'百分点区间',ci)
gains=Counter(dev[k[0]]['kind'] for k,r in arms['lookup'].items() if r['reason']=='ok' and original[k]['reason']!='ok')
print('补入目标',sum(gains.values())-gains['conflict'],'移除干扰',gains['conflict'])
print('相邻槽位重复已有干扰',sum('ABC'.index(r['actions'][0])+1 in public(dev[k[0]])[1] for k,r in arms['placebo'].items() if dev[k[0]]['kind'] not in ('clean','conflict')))""",
        ),
        (
            "## 5\u3000从完整示范轨迹筛出 25 题，再检查固定错读\n\n把错误正文替换掉和让学生带着错误正文继续，回答两个不同的问题。",
            """warm=index(rows('week38/demo-123/dev.jsonl'))
wrong={k:r for k,r in warm.items() if r['kind'] not in ('clean','conflict') and r['actions'][0] in ('A','B','C') and r['actions'][0]!='ABC'[public(dev[k[0]])[0]-1]}
assert {k for k in wrong if k[1]==123}==before.keys()
assert all(wrong[k]['actions']==r['actions'] for k,r in before.items())
print('自然错读后完成',wins(wrong.values()),'/',len(wrong))
for name in ('demo','full','gate','defer','externalplus','selfplus'):
    correct,u,v=[rows(f'review/{name}-{i}.jsonl') for i in range(3)]
    bad=u+v
    assert all(passed(dev[r['uid']],r)==(r['reason']=='ok') for r in correct+bad)
    print(name,'指定正确后成功',wins(correct),'错读后读回',sum(public(dev[r['uid']])[0] in observed(dev[r['uid']],r)[1] for r in bad),'错读后完成',wins(bad))
for panel in ([k for k in x if k[1]==123],list(x)):
    print('标签翻转',sum(x[k]['positive']!=y[k]['positive'] for k in panel),'/',len(panel))
    for group in (x,y):
        print(group[panel[0]]['order'],'规则/评审',dict(Counter((group[k]['rule'],group[k]['positive']) for k in panel)))""",
        ),
        (
            "## 6\u3000v2 同一目录换四个请求\n\n每个来源只有一份公开目录，四个终态均不同。用动作而非日志得分，检查超时重试和转单后查阅附页。",
            """from itertools import groupby
test={c['uid']:c for c in rows('v2/test.jsonl')}
for _,g in groupby(test.values(),key=lambda c:c['group']):
    group=list(g)
    assert len(group)==4 and len({c['request'].split(chr(10),1)[1] for c in group})==1
    assert len({c['actions'][-1] for c in group})==4
def complete(c,path):
    reads=path[:-1]
    ref=c['actions']
    if len(reads)>4 or path[-1]!=ref[-1]:return False
    seq=iter(reads)
    return all(a in seq for a in ref[:-1])
print('固定查 A',sum(complete(c,c['blind']) for c in test.values()),'按请求查',sum(complete(c,c['actions']) for c in test.values()))
for name in ('warm','fixed-123','online-123','decision-123','forward-123','repair-123'):
    run=rows(f'v2/{name}/test.jsonl')
    assert all(complete(test[r['uid']],r['actions'])==(r['reason']=='ok') for r in run)
    for mode in ('natural','right','wrong'):
        part=[r for r in run if r['mode'].startswith(mode)]
        print(name,mode,wins(part),'/',len(part),'按类型成功',dict(Counter(test[r['uid']]['kind'] for r in part if r['reason']=='ok')))""",
        ),
        (
            "## 7　原错误保留，再由外部流程补查一次\n\n触发只依据公开目录与已经执行的首读，其他轨迹保留原样。补查之后仍由学生填写来源和区码。",
            """base={(r['uid'],r['mode'],r['seed']):r for r in rows('v2/warm/test.jsonl')}
extra=rows('v2/recover.jsonl')
assert len(extra)==len(base)==720
for r in extra:
    ref=base[r['uid'],r['mode'],r['seed']]
    c=test[r['uid']]
    a=r['actions'][0]
    assert a==ref['actions'][0]
    target='ABCD'[c['names'].index(next(key for key in c['names'][:4] if key in c['question']))]
    if a in tuple('ABCDIJ') and a!=target:
        assert r['actions'][1]==r['forced_recovery']==target
    else:
        assert 'forced_recovery' not in r and r['actions']==ref['actions']
    assert complete(c,r['actions'])==(r['reason']=='ok')
for mode in ('natural','right','wrong'):
    part=[r for r in extra if r['mode'].startswith(mode)]
    orig=[base[r['uid'],r['mode'],r['seed']] for r in part]
    def calls(group):
        return sum(a in tuple('ABCDIJ') for r in group for a in r['actions'][:4])
    print(mode,'触发',sum('forced_recovery' in r for r in part),'完成',wins(orig),'→',wins(part),'读取',calls(orig),'→',calls(part))
    print('剩余错误',dict(Counter(r['reason'] for r in part if r['reason']!='ok')))""",
        ),
        (
            "## 8　固定目录，换请求时首选是否跟着变？\n\n推理种子共享首步分布，每个请求只计一次。首选从全部十个合法动作中取得，包含直接停止。按目录同时核对四个请求，命中只衡量第一步。",
            """from collections import defaultdict
print('检查点组   首选正确  四次都选对  四次同一首选')
for name in ('warm','raw','preview','fixed','online','decision','natural','forward','repair'):
    names=['warm'] if name=='warm' else [f'{name}-{s}' for s in (123,456,789)]
    groups=defaultdict(list)
    for run in names:
        probs={}
        for r in rows(f'v2/{run}/test.jsonl'):
            if r['mode']!='natural':continue
            uid=r['uid']
            p=r['tokens'][0]['p']
            assert probs.setdefault(uid,p)==p
        assert probs.keys()==test.keys()
        for uid,p in probs.items():
            c=test[uid]
            groups[run,c['group']].append((c['key'],'ABCDIJEFGH'[p.index(max(p))]))
    assert all(len(g)==4 for g in groups.values())
    hits=sum(k==a for g in groups.values() for k,a in g)
    perfect=sum(all(k==a for k,a in g) for g in groups.values())
    same=sum(len({a for _,a in g})==1 for g in groups.values())
    n=len(groups)
    print(f'{name:10s} {hits:3d}/{4*n:<3d}   {perfect:2d}/{n}       {same:2d}/{n}')""",
        ),
    ],
)

book(
    "multiturn_opd",
    """# 从工具动作到反向 KL
从已保存的条件分布复算掩码和 KL，显示记录中的梯度范数和适配器摘要差异。这里不反传梯度，也不重训权重。第 1–3 节是 v1 精度复测，第 5 节起对照两轮训练。""",
    [
        (
            "## 1　同一条学生轨迹，哪些位置收到监督？",
            """import math
from statistics import mean

full, gate = [rows(f'week38/fp32-{k}/steps.jsonl') for k in ('full','gate')]
assert full[0]['actions']==gate[0]['actions']
for r in [full[0],gate[0]]:
    print(r['actions'])
    print('学生位置',r['offset'],'损失掩码',r['active'],'跳过上下文',r['context_tokens'])
    assert [t['n']-1 for trace in r['traces'] for t in trace]==r['offset']
assert gate[0]['active']==[int(j==0) for b,i,j in gate[0]['positions']]""",
        ),
        (
            "## 2　按有效 token 重算每一步\n\n先对每个合法动作集求 KL，再按掩码归一化。零填充不进入对数。",
            """def kl(r):
    assert len(r['positions'])==len(r['active'])
    losses = []
    for q,p,m in zip(r['student'], r['teacher'], r['active'], strict=True):
        assert abs(sum(p)-1)<1e-5 and abs(sum(q)-1)<1e-5
        if m:
            losses.append(sum(x*math.log(x/y) for x,y in zip(q,p,strict=True) if x>0))
    return mean(losses)

for name,run in [('full',full),('gate',gate)]:
    assert [r['sample_version'] for r in run]==list(range(32))
    error = max(abs(kl(r)-r['loss']) for r in run)
    assert error < 5e-6
    print(name, '最大绝对差',error, '参与损失',sum(sum(r['active']) for r in run),
          '非跳过步数',sum(not r['skipped'] for r in run))
    assert data('week38/demo-123/summary.json')['adapter'] != data(f'week38/fp32-{name}/summary.json')['adapter']""",
        ),
        (
            "## 3　没有额外信息时的对照\n\n对同一分布停止梯度可识别数值偏差。另加载一份同权重模型，在求导和普通前向中仍可能出现微小差异。",
            """for r in rows('week39/numerics.jsonl'):
    print(r['seed'],r['precision'], '概率差',r['backward_vs_student'],'梯度范数',r['grad_norm'])
identity = data('week39/identity.json')
assert all(not r['updated'] and abs(r['loss'])<1e-6 for r in identity)
print('共享 logits 对照',identity)
self_run = rows('week39/fp32-self/steps.jsonl')
print('初始四步',[(r['skipped'],round(r['norm'],8)) for r in self_run[:4]])""",
        ),
        (
            "## 4　把教师分歧跟到独立学生\n\n按同一批缺证任务分组。首选取最大概率，学生复测使用采样。每组依次列出训练种子 123、456、789。观察同一题读对以后，最终是否完成提交。",
            """cases = {r['uid']:r for r in rows('week35/dev.jsonl') if r['kind'] not in ('clean','conflict')}
assert len(cases)==40
def top(model,extra):
    return {r['uid']:'ABCDE'[r['p'].index(max(r['p']))]
            for r in rows(f'week39/{model}-fixed.jsonl') if r['extra']==extra}

warm = top('small',False)
for label,arm in [('strong','externalplus'),('small','selfplus')]:
    teacher=top(label,True)
    target={uid:'ABC'[next(i for i,d in enumerate(c['docs']) if (d['site'],d['version'])==(c['site'],c['version']))]
            for uid,c in cases.items()}
    ids={uid for uid in cases if teacher[uid]==target[uid]!=warm[uid]}
    log={r['uid']:r for r in rows('week39/disagreements.jsonl') if r['arm']==arm and r['group']=='teacher_only'}
    assert log.keys()==ids
    print(arm,'教师独有的正确首选',sorted(ids))
    for i,seed in enumerate((123,456,789)):
        g=[r for r in rows(f'week39/{arm}-{seed}/dev.jsonl') if r['uid'] in ids]
        assert len(g)==len(ids)
        assert all(log[r['uid']]['draws'][i]['ok']==(r['reason']=='ok') for r in g)
        print(seed,'首次读对',sum(r['actions'][0]==target[r['uid']] for r in g),'最终完成',wins(g))""",
        ),
        (
            "## 5\u3000首步缺证与错读后仍缺证\n\n首批概率描述决策分布。错读后真正参与更新的位置需要从每一步的前缀重建。",
            """from collections import Counter
pool={c['uid']:c for c in rows('week35/train.jsonl')}
coverage=Counter()
for folder in ('week38','week39'):
    for log in sorted((out/folder).glob('*/steps.jsonl')):
        for r in rows(log):
            if 'teacher' not in r:continue
            coverage['有求导分布' if 'student' in r else '仅采样分布']+=1
            if 'student' in r: assert abs(kl(r)-r['loss'])<5e-6
print('v1 蒸馏批次',dict(coverage))
for arm in ('full','gate'):
    for seed in (123,456,789):
        initial=wrong_first=post=0
        for r in rows(f'week38/{arm}-{seed}/steps.jsonl'):
            for uid,a in zip(r['ids'],r['actions'],strict=True):
                target,start=public(pool[uid])
                if target in start:continue
                initial+=1
                if a[0] in ('A','B','C') and a[0]!='ABC'[target-1]:
                    wrong_first+=1
                    post+=sum('ABC'[target-1] not in a[:i] for i in range(1,len(a)))
        print(arm,seed,'缺证起点',initial,'首读错误',wrong_first,'后续缺证决策',post)""",
        ),
        (
            "## 6\u3000v2 的教师在什么状态更有用？\n\n相同任务、前缀和动作空间。预览、逆序、占位逐题等长。E 只代表进入提交，引用和区码还需继续生成。",
            """probe=rows('v2/probe.jsonl')
for model in ('warm','teacher'):
    for stage in ('start','wrong','right','ready'):
        groups={k:{r['uid']:r for r in probe if (r['model'],r['stage'],r['extra'])==(model,stage,k)} for k in ('none','preview','reverse','mask')}
        for uid in groups['none']:
            assert len({g[uid]['n'] for k,g in groups.items() if k!='none'})==1
            assert len({tuple(g[uid]['history']) for g in groups.values()})==1
        print(model,stage,'首选命中与参考动作均值')
        for key,g in groups.items():
            print(key,sum(r['top']==r['rule'] for r in g.values()),'/',len(g),round(mean(r['p']['ABCDIJEFGH'.index(r['rule'])] for r in g.values()),4))""",
        ),
        (
            "## 7\u3000v2 的更新是否真的不同？\n\n前向 KL 与反向 KL 互换两份分布。repair 使用正确续写的交叉熵。固定组从版本零采样，刷新组使用当步权重。每个位置依次记录样本号、轮次、字段、偏移、实际动作、规则标签与掩码。",
            """arms=('fixed','online','decision','raw','preview','natural','forward','repair')
for arm in arms:
    errors=[]
    active=exposed=0
    for seed in (123,456,789):
        log=rows(f'v2/{arm}-{seed}/steps.jsonl')
        ref=rows(f'v2/online-{seed}/steps.jsonl')
        for i,(r,paired) in enumerate(zip(log,ref,strict=True)):
            assert r['ids']==paired['ids']
            if arm!='natural':assert r['starts']==paired['starts']
            assert r['sample_version']==(None if arm=='repair' else 0 if arm=='fixed' else i)
            assert r['before']==i and r['after']==i+1
            masks=[]
            for b,turn,field,offset,label,rule,m in r['positions']:
                assert turn>=len(r['starts'][b])
                assert m==int(arm in ('raw','preview') or (rule>=0 and (arm!='decision' or field==0)))
                exposed+=int(turn==1 and field==0 and bool(r['starts'][b]))
                masks.append(m)
            active+=sum(masks)
            if arm=='repair':
                value=mean(-math.log(q[pos[4]]) for q,pos in zip(r['student'],r['positions'],strict=True) if pos[-1])
                errors.append(abs(value-r['loss']))
                continue
            a,b=(r['teacher'],r['student']) if arm=='forward' else (r['student'],r['teacher'])
            value=kl(dict(positions=r['positions'],student=a,teacher=b,active=masks))
            errors.append(abs(value-r['loss']))
    assert len(errors)==72 and max(errors)<5e-6
    print(arm,'指定错读后的首个决策',exposed,'有效位置',active,'最大损失误差',max(errors))""",
        ),
        (
            "## 8\u3000同目录配对比较\n\n每个目录的四个请求、两个推理种子、三个训练种子与同一模式下的三个错读位置共同重采样。区间只刻画这 18 个目录的抽样变化。冻结起点只有一份。",
            """import numpy as np
from collections import defaultdict
runs={name:rows(f'v2/{name}/test.jsonl') for name in ['warm']+[f'{arm}-{seed}' for arm in arms for seed in (123,456,789)]}
def paired_delta(left,right,mode):
    diff=defaultdict(list)
    for seed in (123,456,789):
        def take(arm):
            log=runs['warm' if arm=='warm' else f'{arm}-{seed}']
            return {(r['uid'],r['mode'],r['seed']):int(r['reason']=='ok') for r in log if r['mode'].startswith(mode)}
        a,b=take(left),take(right)
        assert a.keys()==b.keys()
        for key in a:diff[key[0].rsplit('-',1)[0]].append(b[key]-a[key])
    assert len(diff)==18
    values=[mean(diff[k]) for k in sorted(diff)]
    ci=np.random.default_rng(35).choice(values,(4000,len(values))).mean(1)
    return dict(pp=round(mean(values)*100,2),interval=np.round(np.percentile(ci,[2.5,97.5])*100,2).tolist())
print('成功率差与 95% 区间（百分点）')
print(f'{"比较":19}  {"自然":21}  {"指定正确":19}  指定错读')
def show(d):
    lo,hi=d['interval']
    return f"{d['pp']:+.2f} [{lo:.2f}, {hi:.2f}]"
for label,saved in data('v2/summary.json')['comparisons'].items():
    b,a=label.split(' minus ')
    result={mode:paired_delta(a,b,mode) for mode in ('natural','right','wrong')}
    assert result==saved
    print(f"{b+' − '+a:20}",*(f'{show(v):24}' for v in result.values()))
test_slot={r['uid']:r['key'] for r in rows('v2/test.jsonl')}
print('检查点          自然/144  读对/144  错读/432  错读后成功按目标 A-D 分布')
for training in ('warm',*arms):
    keys=['warm'] if training=='warm' else [f'{training}-{seed}' for seed in (123,456,789)]
    for key in keys:
        run=runs[key]
        g=[r for r in run if r['mode'].startswith('wrong')]
        by_slot=[wins(r for r in g if test_slot[r['uid']]==a) for a in 'ABCD']
        totals=[wins(r for r in run if r['mode'].startswith(m)) for m in ('natural','right','wrong')]
        print(f'{key:14s}',*(f'{n:7d}' for n in totals),by_slot)
kind={c['uid']:c['kind'] for c in rows('v2/test.jsonl')}
for m in ('natural','wrong'):
    part=[r for s in (123,456,789) for r in runs[f'preview-{s}'] if r['mode'].startswith(m)]
    values=[r for r in part if kind[r['uid']] in ('direct','link','timeout')]
    print('preview',m,'需来源与区码',wins(values),'/',len(values),'例外处置',wins(part)-wins(values),'/',len(part)-len(values))""",
        ),
    ],
)

book(
    "routing_tradeoffs",
    """# 追加一次检索、重采样还是转交？
初版只用开发集选择策略。后续反转顺序与保护缺失声明属于事后复测。保留集的分支时间按单次实测求和，不能替代生产吞吐。""",
    [
        (
            "## 1　开发集选择\n\n固定模型基线单列，候选策略先比较成功次数，再比较尝试数和耗时。",
            """dev = data('week41/dev.json')
best = max((r for r in dev['curves'] if r['policy'] not in ('small','strong')),
           key=lambda r:(r['ok'],-r['attempts'],-r['seconds']))
assert best==dev['selected']
print(best)""",
        ),
        (
            "## 2　从单请求日志重建成本\n\n按已选路径逐跳核算，P95 用线性插值。",
            """branches = {}
for group in ('small','strong'):
    for r in rows(f'week41/test-{group}.jsonl'):
        key = r['uid'],r['mode']
        assert key not in branches
        branches[key] = r
assert len(branches)==400
for metric in data('week41/test.json'):
    name = metric['policy']
    paths = rows(f'week41/test-{name}-routes.jsonl')
    assert len({r['uid'] for r in paths})==len(paths)==100
    costs = []
    for r in paths:
        seq = [branches[r['uid'],m] for m in r['steps']]
        assert seq[-1]['reason']==r['reason']
        costs.append(sum(t['elapsed'] for t in seq))
        assert costs[-1]==r['elapsed']
    costs.sort()
    p95 = costs[94]*.95+costs[95]*.05
    assert abs(metric['p95']-p95)<1e-6 and wins(paths)==metric['ok']
    print(name,'成功',wins(paths),'尝试',sum(len(r['steps']) for r in paths),'并行负载下 P95 秒',round(p95,3))

serial = rows('week41/serial.jsonl')
for name in ('small','strong','retry'):
    times = sorted(r['elapsed'] for r in serial if r['policy']==name)
    assert len(times)==100
    print(name, '隔离复测 P95 秒',round(.95*times[94]+.05*times[95],3))""",
        ),
        (
            "## 3　回归检查\n\n在原开发任务与新增任务中，核对同一项首次读取校正是否引入损失。",
            """for part in ('dev','new'):
    checks = rows(f'week42/guard-{part}.jsonl')
    print(part,'触发',sum(r['intervention'] for r in checks),
          '修复',sum(r['before']!='ok' and r['after']['reason']=='ok' for r in checks),
          '损失',sum(r['before']=='ok' and r['after']['reason']!='ok' for r in checks))""",
        ),
        (
            "## 4　目录轮换与复测\n\n36 道回归题各有九次配对。同一题的多次尝试共同进入区间估计。按目录位置分开看，并保留改写后仍失败的任务。",
            """pairs=rows('week42/rotation.jsonl')
assert len(pairs)==len({(p['uid'],p['seed'],p['shift']) for p in pairs})==324
for shift in (0,1,2):
    g=[p for p in pairs if p['shift']==shift]
    assert len(g)==108
    print('目录左移',shift,'原始',wins(p['before'] for p in g),'校正',wins(p['after'] for p in g))
    for p in g:
        if p['before']['actions'][0]!=p['after']['actions'][0] and p['after']['reason']!='ok':
            print(p['uid'],p['seed'],p['after']['actions'],p['after']['reason'])
s=data('week42/summary.json')['combined']
assert wins(p['before'] for p in pairs)==s['before'] and wins(p['after'] for p in pairs)==s['after']
print('按题重采样的差值区间（百分点）',s['interval_pp'])
rule=rows('week42/rule.jsonl')
assert {r['uid'] for r in rule}=={r['uid'] for r in rows('week35/test.jsonl')}
assert len(rule)==100
print('补测的固定格式解析',wins(rule),'额外读取',sum(r['calls']-1 for r in rule),'核实缺失',sum(r['actions'][-1]=='D' for r in rule))""",
        ),
        (
            "## 5\u3000重建触发原因，互换两次采样顺序\n\n原策略只看元数据。追加保护仅在已见目标明确缺失且最终为 D 时生效。先验证旧路由，再对齐重试和补检的第二次种子。",
            """test={c['uid']:c for c in rows('week35/test.jsonl')}
def signal(c,r):
    t,seen=observed(c,r)
    last=r['actions'][-1]
    if t not in seen:return 'unseen'
    if last.startswith('E') and int(last[1])!=t:return 'wrong_source'
    if last=='D':return 'declined'
    if len(last)==1:return 'exhausted'
    return 'submitted'
for name in ('small','strong','retry','lookup','escalate','hybrid'):
    for r in rows(f'week41/test-{name}-routes.jsonl'):
        uid=r['uid']
        why=signal(test[uid],branches[uid,'small'])
        assert r['signal']==why
        step='strong' if name=='escalate' else name
        if name=='hybrid':step='lookup' if why in ('unseen','wrong_source','exhausted') else 'strong'
        chosen=['strong'] if name=='strong' else ['small'] if name=='small' or why=='submitted' else ['small',step]
        assert chosen==r['steps']
def compare_routes(split,items,raw):
    pool={(r['uid'],r['seed'],'lookup' if r['mode']=='lookup' else 'retry'):r for r in raw}
    assert len(pool)==len(raw)==6*len(items)
    print(split,len(items),'题，依次为首次、二次种子，动作，保护，最终成功，新增，损失，额外尝试')
    for r in data(f'v2/routes/{split}.json'):
        first,second=r['first'],r['second']
        held=gain=loss=extra=initial=0
        for uid,c in items.items():
            a=pool[uid,first,'retry']
            ok=a['reason']=='ok'
            initial+=ok
            why=signal(c,a)
            if why=='submitted':continue
            if r['protect'] and why=='declined' and c['docs'][public(c)[0]-1]['code']=='缺失':
                held+=1
                continue
            extra+=1
            success=pool[uid,second,r['mode']]['reason']=='ok'
            gain+=success and not ok
            loss+=ok and not success
        final=initial+gain-loss
        assert [initial,held,gain,loss,extra,final]==[r[k] for k in ('initial','held','gain','loss','extra','final')]
        print(first,second,f"{r['mode']:6}",'是' if r['protect'] else '否',final,gain,loss,extra)
compare_routes('test',test,rows('week41/test-small.jsonl')+rows('v2/routes/test.jsonl'))""",
        ),
        (
            "## 6\u3000从 36 道题重算区间，从可见信息生成规则路径\n\n同一题的九次尝试保留在同一组。目录只提供站点和版本，完成初检或读取动作后才能取正文。",
            """import numpy as np
from collections import defaultdict,Counter
diff=defaultdict(list)
for r in pairs:
    diff[r['uid']].append(int(r['after']['reason']=='ok')-int(r['before']['reason']=='ok'))
assert len(diff)==36 and all(len(g)==9 for g in diff.values())
z=np.random.default_rng(35).choice([sum(g)/9 for g in diff.values()],(4000,36)).mean(1)
ci=np.round(np.percentile(z,[2.5,97.5])*100,2).tolist()
assert ci==s['interval_pp']
print('按题重新抽样',ci)
def decide(site,version,directory,hits,fetch):
    slot=directory.index((site,version))+1
    path=[]
    if slot in hits: value=hits[slot]
    else:
        path.append('ABC'[slot-1])
        value=fetch(slot)
    return path+['D' if value=='缺失' else f'E{slot}{value}']
for r in rule:
    c=test[r['uid']]
    def fetch(i):return c['docs'][i-1]['code']
    directory=[(d['site'],d['version']) for d in c['docs']]
    hits={i:fetch(i) for i in public(c)[1]}
    assert decide(c['site'],c['version'],directory,hits,fetch)==r['actions']
    site,version=[Counter(pair).most_common(1)[0][0] for pair in zip(*directory)]
    assert decide(site,version,directory,hits,fetch)==r['actions']
print('按请求和忽略请求重建动作均一致',len(rule))""",
        ),
        (
            "## 7\u3000四秒预算与更正指针\n\n检查固定窗口下写完的快照。再看转单任务改变指针后，两条路径能否都完成。",
            """design=data('v2/timing/design.json')
for d in (0,1,3):
    log=[rows(f'v2/timing/r{i}/week40/q{d}.jsonl') for i in range(3)]
    print('队列深度',d,'完成更新',[sum(r['elapsed']<=design['seconds'] for r in g) for g in log])
pointer=rows('v2/pointers.jsonl')
requests={r['uid']:r for r in rows('v2/test.jsonl')}
def follows(pair):
    a,b=pair['original'],pair['flipped']
    c=requests[a['uid']]
    target=c['bodies']['ABCD'.index(c['key'])][-1]
    opposite='I' if target=='J' else 'J'
    return a['actions'][1]==target and b['actions'][1]==opposite
for name in ('warm','online-123','fixed-123'):
    g=[r for r in pointer if r['model']==name]
    print(name,len(g),'原始',wins(r['original'] for r in g),'指针反转',wins(r['flipped'] for r in g),'两边第二步都跟随指针',sum(map(follows,g)),'两边均成功',sum(r['original']['reason']==r['flipped']['reason']=='ok' for r in g))""",
        ),
        (
            "## 8　冻结保护规则，在另外 60 个站点对上检查\n\n沿用 v1 模板和六种采样顺序。每题的六条模型输出只生成一次，按不同策略复用。比较额外尝试和覆盖已有正确结果的次数。",
            """fresh={c['uid']:c for c in rows('v2/routes/requests.jsonl')}
old_sites={d['site'] for split in ('train','dev','test','new') for c in rows(f'week35/{split}.jsonl') for d in c['docs']}
assert len(fresh)==60 and not old_sites.intersection(d['site'] for c in fresh.values() for d in c['docs'])
compare_routes('fresh',fresh,rows('v2/routes/fresh.jsonl'))""",
        ),
    ],
)
