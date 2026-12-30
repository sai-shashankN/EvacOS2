"""Print a training log in blocks of steps: python evacsim/experiments/trend.py LOG [block]"""
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith('{"step"')]
size = int(sys.argv[2]) if len(sys.argv) > 2 else 25
for i in range(0, len(rows), size):
    block = rows[i:i + size]
    mean = lambda key: sum(row[key] or 0 for row in block) / len(block)
    print(f'steps {block[0]["step"]}-{block[-1]["step"]}: reward {mean("mean_reward"):+.3f}, wrong way {mean("wrong_way_share"):.1%}, '
          f'unanswered {mean("unanswered_share"):.1%}, all 8 equal {mean("equal_reward_prompt_share"):.0%}, '
          f'length {mean("completion_length"):.0f}, {mean("seconds"):.1f} s/step')
