import re
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

FIELDS = ('realism','instruction','scale_error','blocked')
RANGES = (range(1,6),range(2),range(-1,2),range(-1,2))


def interval(values):
    if not values:
        return None
    data = np.asarray(values)
    draws = np.random.default_rng(20261214).choice(data,(5000,len(data))).mean(1)
    return dict(n=len(data),mean=float(data.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def summarize(key, votes):
    active = {r['token']:r for r in key if r['status']=='ok'}
    groups = {r['group'] for r in active.values()}
    modes = sorted({r['mode'] for r in key})
    seen = set()
    chosen = Counter()
    scores = defaultdict(list)
    for vote in votes:
        participant = vote.get('respondent','')
        if not re.fullmatch('[a-f0-9]{32}',participant) or participant in seen:
            raise ValueError('Missing or repeated respondent')
        seen.add(participant)
        if vote.get('survey')!=key[0]['survey'] or not active:
            raise ValueError('Wrong survey')
        if set(vote['answers'])!=set(active) or set(vote['choices'])!=groups:
            raise ValueError('Incomplete survey')
        for token, response in vote['answers'].items():
            if len(response)!=4 or any(type(v)!=int or v not in domain for v,domain in zip(response,RANGES)):
                raise ValueError('Invalid score')
            scores[token].append(response)
        for group, token in vote['choices'].items():
            if token!='none' and active.get(token,{}).get('group')!=group:
                raise ValueError('Choice from wrong group')
            chosen['none' if token=='none' else active[token]['mode']] += 1
    result = dict(participants=len(seen),images=len(active),houses=len(groups),planned=len(key),
                  missing=Counter(r['status'] for r in key if r['status']!='ok'),
                  images_with_three=sum(len(v)>=3 for v in scores.values()),
                  none=chosen['none'],chosen={m:chosen[m] for m in modes},
                  agreement={},scores={m:{} for m in modes})
    for i,field in enumerate(FIELDS):
        values = {m:{} for m in modes}
        match = []
        for token,replies in scores.items():
            valid = [reply[i] for reply in replies if reply[i]!=-1]
            match.extend(a==b for a,b in combinations(valid,2))
            if valid:
                row = active[token]
                values[row['mode']][row['house_id']] = float(np.mean(valid))
        result['agreement'][field] = sum(match)/len(match) if match else None
        for mode,homes in values.items():
            result['scores'][mode][field] = interval(list(homes.values()))
        for a,b in [('D','A'),('B','A'),('C','A'),('A','A0')]:
            shared = sorted(values[a].keys() & values[b].keys())
            result.setdefault(a+'-'+b,{})[field] = interval([values[a][h]-values[b][h] for h in shared])
    return result
