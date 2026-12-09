#!/usr/bin/env python3
"""Generate a Chinese report from the completed, audited 100-item result."""
import argparse, datetime, json, re
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
if (a.root/'score100.exit-code').read_text().strip()!='0': raise SystemExit('Scoring has not completed successfully')
x=json.loads((a.root/'exploratory-score100.json').read_text())
if x['n_per_stream']!=100: raise SystemExit('Unexpected count')
labels={'baseline':'直接移植','text':'仅文本','image':'仅图片','both':'图文'}
arms=('greedy','vote_no_rewrite','select_no_memory','tf_ttcl_mm_direct')
out=['# Tutor 改写与语义验证：100 题探索性对照','',
'每组是独立在线规则流，同一数据集均使用已审计的前 100 题、相同题序及图片哈希。原计划为 400 题，按要求在第 100 条预测提交后停止；额外开始的调用不计入统计。六条流均完成无标签审计后才读取标签评分。数据曾反复用于开发，结果仅供探索，不作为最终效果结论。','',
'ScienceQA 按选项字母计算准确率；TextVQA 使用固定哈希的本地 MMF 十答案软分，长回答按固定规则抽取，尚未验证与官方 EvalAI 一致。冻结 VLM 的语义验证是模型判断，不保证语义不变；回退后的重组未单独联合验证。','',
'| 数据集 | 改写模式 | Greedy | 原题投票 | 无规则选择 | 完整方法 |','| --- | --- | ---: | ---: | ---: | ---: |']
for ds,title in [('scienceqa_img','ScienceQA'),('textvqa','TextVQA')]:
 for mode in ('baseline','text','image','both'):
  vals=x['datasets'][ds]['mean_score'][mode]
  out.append('| '+title+' | '+labels[mode]+' | '+' | '.join(f"{100*vals[k]:.2f}%" for k in arms)+' |')
out += ['', '下表的回退率分母为每流 400 次 Tutor 改写；逐部分验证的分母为实际执行验证的尝试次数，操作无效等未进入验证的尝试不在分母中。模型判断通过率不等于真实语义正确率。','',
'| 流 | 改写回退 | 文本验证通过 | 图片验证通过 | 输入 token | 输出 token | 模型调用延迟合计（秒） |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for name,stats in x['rewrite_statistics'].items():
 def v(key):
  z=stats['verification_results_per_attempt'][key]; total=sum(z.values()); return (str(z.get('True',0))+'/'+str(total)) if total else '不适用'
 fallback=sum(v for k,v in stats['fallback_reasons'].items() if k!='none')
 out.append(f"| {name} | {fallback}/{stats['rewrites']} ({100*fallback/stats['rewrites']:.1f}%) | {v('text_validation')} | {v('image_validation')} | {stats['input_tokens']} | {stats['output_tokens']} | {stats['call_latency_seconds']:.1f} |")
out+=['','实际调用延迟之和不是端到端墙钟时间；共享调用不会在上述 token 数中重复计数。各流被要求在 100 条处停止，非零 worker 退出码为主动停止；原 400 题清单未被改写。','', '| 流 | 截断候选记录数 | 端到端耗时 | 采样显存占比峰值 |','| --- | ---: | ---: | ---: |']
peaks={str(i):0 for i in range(6)}
for line in (a.root/'hcu-monitor.log').read_text().splitlines():
 z=line.split()
 if len(z)>=6 and z[0] in peaks and z[5].endswith('%'):
  try: peaks[z[0]]=max(peaks[z[0]],int(z[5][:-1]))
  except ValueError: pass
for i,name in enumerate(('scienceqa_img_text','scienceqa_img_image','scienceqa_img_both','textvqa_text','textvqa_image','textvqa_both')):
 log=(a.root/name/'worker.log').read_text(); st=re.search(r'^START=(.+)$',log,re.M); en=re.search(r'^END=(.+)$',log,re.M)
 duration='未知'
 if st and en:
  sec=(datetime.datetime.fromisoformat(en.group(1))-datetime.datetime.fromisoformat(st.group(1))).total_seconds(); duration=f'{sec/3600:.2f} 小时'
 out.append(f"| {name} | {len(x['audits'][name]['truncated_candidate_calls'])} | {duration} | {peaks[str(i)]}% |")
out += ['', '显存为 30 秒采样的 HCU 占用百分比峰值，可能漏掉瞬时峰值；候选截断记录跨实验臂可能包含共享调用。各流的失败/停止记录和完整推理保留在海光服务器。',
'','服务器结果：`/data/cp-experiments/mm-ttcl-rewrite-dev400-20261209/results/exploratory-score100.json`。','']
a.output.write_text('\n'.join(out),encoding='utf-8')
