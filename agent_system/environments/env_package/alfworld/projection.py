                                                                  
                                  
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

from typing import List
import re

def _find_last_admissible_action(text: str, action_pool: List[str]):

    best = None
    for action in action_pool:
        normalized = action.strip().lower()
        if not normalized:
            continue
        matches = list(
            re.finditer(
                rf"(?<!\w){re.escape(normalized)}(?!\w)",
                text,
            )
        )
        if not matches:
            continue
        candidate = (matches[-1].start(), len(normalized), normalized)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    return None if best is None else best[2]

def alfworld_projection(actions: List[str], action_pools: List[List[str]]):

    valids = [0] * len(actions)

    for i in range(len(actions)):
        original_str = actions[i]
        normalized = original_str.lower()

        if re.search(r"[\u4e00-\u9fff]", original_str):
            actions[i] = normalized[-30:]
            continue

        tagged = re.search(r"<action>\s*(.*?)\s*</action>", normalized, re.DOTALL)
        if tagged is not None:
            candidate = tagged.group(1).strip()
            if candidate in {action.strip().lower() for action in action_pools[i]}:
                actions[i] = candidate
                valids[i] = 1
                continue

        fallback = _find_last_admissible_action(normalized, action_pools[i])
        if fallback is not None:
            actions[i] = fallback
            valids[i] = 1
        else:
            actions[i] = normalized[-30:]

    return actions, valids
