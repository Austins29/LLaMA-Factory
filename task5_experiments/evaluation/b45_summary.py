"""Pair H4 and empty-history predictions, and update the experiment reports."""
from pathlib import Path
import json
from html import escape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'baseline_analysis/results/b45'


def summarize():
    preds = json.loads((OUT/'history_predictions.json').read_text())
    by_key = {(r['pair'], r['goal'], r['mode']): r for r in preds}
    assert len(by_key) == len(preds) == 32
    details = []
    totals = {}
    for mode in ('H4', 'empty'):
        correct = pairs = switches = forward = 0
        for i in range(1, 9):
            group = [r for r in preds if r['pair'] == i and r['mode'] == mode]
            assert len(group) == 2 and not set(group[0]['optimal']) & set(group[1]['optimal'])
            hits = sum(r['action'] in r['optimal'] for r in group)
            correct += hits
            pairs += hits == 2
            switches += group[0]['action'] != group[1]['action']
            forward += sum(r['action'] == 'F' for r in group)
        totals[mode] = dict(correct=correct, pairs=pairs, switches=switches, forward=forward)
    gains = losses = changes = 0
    for r in preds[:16]:
        assert r['mode'] == 'H4'
        other = by_key[r['pair'], r['goal'], 'empty']
        good, new = r['action'] in r['optimal'], other['action'] in r['optimal']
        gains += new and not good
        losses += good and not new
        changes += r['action'] != other['action']
        details.append(f"<tr><td>{r['pair']}</td><td>{escape(r['goal'])}</td><td>{r['optimal']}</td><td>{r['action']}</td><td>{other['action']}</td></tr>")
    assert totals['empty']['correct'] - totals['H4']['correct'] == gains - losses
    summary = dict(totals=totals, changed=changes, gained=gains, lost=losses, archived_H4_agreement=totals['H4']['forward'])
    (OUT/'history_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    h,e = totals['H4'],totals['empty']
    section = f"""<section id="history45"><h2>B4.5 · 清空动作历史的配对实验</h2>
<p>8 张重建的验证画面，每张图各有两个目标。实际运行双轮 LoRA 贪心解码 32 次。带历史时有 {h['forward']}/16 次与 B4 记录的前进预测一致。</p>
<table><thead><tr><th>条件</th><th>单步正确</th><th>两个目标均正确</th><th>更换目标后改变动作</th><th>前进</th></tr></thead><tbody>
<tr><td>最近至多四步</td><td>{h['correct']}/16</td><td>{h['pairs']}/8</td><td>{h['switches']}/8</td><td>{h['forward']}/16</td></tr>
<tr><td>清空历史</td><td>{e['correct']}/16</td><td>{e['pairs']}/8</td><td>{e['switches']}/8</td><td>{e['forward']}/16</td></tr></tbody></table>
<p>相同图与指令下，共 {changes} 个预测改变，新增正确 {gains} 个，丢失原本正确 {losses} 个。此组覆盖七个布局，每对有一个目标允许前进。结果反映这些固定位置的单步选择。</p>
<details><summary>逐项查看 16 个对照（F 前进，L 左转，R 右转）</summary><table><thead><tr><th>画面</th><th>目标</th><th>最优集合</th><th>有历史</th><th>空历史</th></tr></thead><tbody>{''.join(details)}</tbody></table></details></section>"""
    for name in ['b45','progress']:
        p=ROOT/'reports'/(name+'.html');s=p.read_text()
        if '<section id="history45">' in s:
            a=s.index('<section id="history45">');b=s.index('</section>',a)+10;s=s[:a]+s[b:]
        a=s.index('id="b45"');a=s.rindex('<section',0,a)
        s=(s[:a]+section+s[a:]).replace('href="#b45">最新结论','href="#history45">最新结论')
        s=s.replace('历史消融与新视角推理仍待执行。','历史消融结果见本页配对实验。').replace('B4.5 清空动作历史后的 16 次预测仍待执行。','B4.5 历史消融结果见本页配对实验。').replace('下一项为恢复原 B4 的 plan.json 并对齐 8 对样本的精确帧号。','已根据原图和目标框重建 8 对样本。')
        p.write_text(s)
    print(summary)

if __name__ == '__main__':
    summarize()
