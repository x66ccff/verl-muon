                                                                  
                                  
 
                                                                 
                                                                  
                                         
 
                                                
 
                                                                     
                                                                   
                                                                          
                                                                     
                                

from typing import List, Tuple, Dict, Union, Any
from collections import defaultdict
import torch
import numpy as np
from functools import partial
import os
from agent_system.environments.prompts import *
from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.memory import SimpleMemory
from omegaconf import OmegaConf

def parse_gamefile(infos):
    gamefile = []
    for info in infos:
        if 'extra.gamefile' in info:
            gamefile.append(info['extra.gamefile'])
        else:
            gamefile.append(None)
    return gamefile

def set_gamefile(infos, gamefile):
    for i in range(len(infos)):
        if 'extra.gamefile' in infos[i]:
            infos[i]['extra.gamefile'] = gamefile[i]
        else:
            infos[i]['extra.gamefile'] = None
    return infos

class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs):
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
                                       
        self.memory.reset(batch_size = len(text_obs))
        self.tasks = []
        self.extract_task(text_obs)

        text_location_holding,text_item_location=self.get_location_holding(infos)
        new_text_obs=[]
        for text_obs_,text_location_holding_,text_item_location_ in zip(text_obs,text_location_holding,text_item_location):
            new_text_obs.append(f"{text_obs_} {text_location_holding_} {text_item_location_}")

        text_obs_location_holding_commands=[]
        for text_obs_,text_location_holding_,text_item_location_,commands in zip(text_obs,text_location_holding,text_item_location,self.envs.get_admissible_commands):
            text_obs_location_holding_commands.append(f"{text_obs_} {text_location_holding_} {text_item_location_} {','.join(sorted(commands))}")

        text_location_holding_commands=[]
        for text_location_holding_,text_item_location_,commands in zip(text_location_holding,text_item_location,self.envs.get_admissible_commands):
            text_location_holding_commands.append(f"{text_location_holding_} {text_item_location_} {','.join(sorted(commands))}")

        text_obs=new_text_obs

        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
                                                                                                             
        return {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs_location_holding_commands}, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        text_location_holding,text_item_location=self.get_location_holding(infos)
        
        new_text_obs=[]
        for text_obs_,text_location_holding_,text_item_location_ in zip(text_obs,text_location_holding,text_item_location):
            new_text_obs.append(f"{text_obs_} {text_location_holding_} {text_item_location_}")

        text_location_holding_commands=[]
        for text_location_holding_,text_item_location_,commands in zip(text_location_holding,text_item_location,self.envs.get_admissible_commands):
            text_location_holding_commands.append(f"{text_location_holding_} {text_item_location_} {','.join(sorted(commands))}")

        text_obs_location_holding_commands=[]
        for text_obs_,text_location_holding_,text_item_location_,commands in zip(text_obs,text_location_holding,text_item_location,self.envs.get_admissible_commands):
            text_obs_location_holding_commands.append(f"{text_obs_} {text_location_holding_} {text_item_location_} {','.join(sorted(commands))}")

        text_obs=new_text_obs

        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

                                   
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

                                                                                                                   
        next_observations = {'text': full_text_obs, 'image': image_obs, 'anchor': text_obs_location_holding_commands}
        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def get_location_holding(self,infos):
        text_location_holding=[]
        text_item_location=[]
        for info in infos:
            items_info=info['items_info']
            obs_location=info['obs_location']
            obs_holding=info['obs_holding']
            item_location=info['item_location']
            holding_state_holding=''
            for k,v in items_info.items():
                if k in obs_holding:
                    for s,ok in v.items():
                        if ok:
                            holding_state_holding+=f"{s} "
            if holding_state_holding != '':
                holding_state_holding=f"({holding_state_holding.strip()})"
            elif obs_holding!='nothing':
                holding_state_holding=f"(unprocessed)"
            obs_item_location=''

            for obj,location in item_location.items():
                holding_state=""
                if obj in items_info:
                    obj_state_dict=items_info[obj]
                    for s,ok in obj_state_dict.items():
                        if ok:
                            holding_state+=f"{s} "
                if holding_state != "":
                    holding_state=f"({holding_state.strip()})"
                elif holding_state == "":
                    holding_state=f"(unprocessed)"

                if location['old_location']!=location['new_location']:
                    obs_item_location+=f"{obj}"
                    obs_item_location+=f"{holding_state} from {location['old_location']} move to {location['new_location']};"
                elif (holding_state!="(unprocessed)") and (obs_holding!=obj):
                    obs_item_location+=f"{obj}"
                    obs_item_location+=f"{holding_state} from {location['old_location']} move to {location['new_location']};"  

            if obs_item_location !="":
                obs_item_location=f"History moving list by you: {obs_item_location}"
            text_item_location.append(obs_item_location)
            text_location_holding.append(f"Location: {obs_location}. Items in hand (status): {obs_holding}{holding_state_holding}.")
        return text_location_holding, text_item_location

    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find('Your task is to: ')
            
            if task_start != -1:
                self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
            else:
                raise ValueError("Task description not found in text observation.")
        

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False) -> List[str]:

        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(text_obs)):
                                                     
            reformatted_admissible_actions = "\n ".join(f"'{s}'" for s in admissible_actions[i] if s != 'help')

            if init or self.config.env.history_length <= 0:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )
            else:
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    admissible_actions=reformatted_admissible_actions
                )

            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
                                               
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                success['success_rate'].append(won_value)
                
                                                
                gamefile = info.get("extra.gamefile")
                if gamefile:
                    self._process_gamefile(gamefile, won_value, success)
                return                                            

    def _process_gamefile(self, gamefile, won_value, success):
        tasks = [
            "pick_and_place",
            "pick_two_obj_and_place",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "pick_clean_then_place_in_recep",
        ]
        
        for task in tasks:
            if task in gamefile:
                success[f"{task}_success_rate"].append(won_value)
                break

class WebshopEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
    
    def reset(self, kwargs) -> Dict[str, Any]:
        obs, infos = self.envs.reset()
        self.tasks = self.extract_task(obs)
        obs = self.format_obs(obs)
                                             
        observations = {'text': self.build_text_obs(obs, infos, init=True), 
                        'image': None, 
                        'anchor': obs.copy()
                        }
        self.pre_text_obs = obs
        self.memory.reset(batch_size = len(infos))
        return observations, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)

        next_obs = self.format_obs(next_obs)

        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        self.pre_text_obs = next_obs

        next_observations = {
            'text': self.build_text_obs(next_obs, infos),
            'image': None,
            'anchor': next_obs.copy()
        }
                                   
        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])

        rewards = to_numpy(rewards)
        dones = to_numpy(dones)

        return next_observations, rewards, dones, infos

    def extract_task(self, text_obs: List[str]):
        tasks = []
        for obs in text_obs:
            if '[SEP]' in obs:
                parts = obs.split(" [SEP] ")
                assert parts[1]=='Instruction:'
                tasks.append(parts[2])
            else:
                parts = obs.split("\n")
                assert parts[1]=='Instruction: '
                tasks.append(parts[2])
        return tasks
    
    def format_obs(self, text_obs):
        postprocess_text_obs = []
        for i in range(len(text_obs)):
            parts = text_obs[i].split(" [SEP] ")
                                                 
            try:
                index = parts.index(self.tasks[i])
                reformatted_obs = " [SEP] ".join(f"'{p}'" for p in parts[index+1:])
            except:
                reformatted_obs = text_obs[i]

            postprocess_text_obs.append(reformatted_obs)

        return postprocess_text_obs
    
    def format_avail_actions(self, avail):
        actions = []

        for key in avail.keys():
            if key not in ["has_search_bar", "clickables"]:
                raise ValueError(f"Unknown key in available actions: {key}")

        if avail["has_search_bar"]:
            actions.append("search[<your query>]")

        for txt in avail["clickables"]:
            actions.append(f"click[{txt}]")

        return actions
            
    def build_text_obs(self, text_obs: List[str], infos: List[List[str]], init: bool = False) -> List[str]:

        postprocess_text_obs = []
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                    self.config.env.history_length,
                    obs_key="text_obs",
                    action_key="action")
            
        for i in range(len(text_obs)):
            
            available_actions = self.format_avail_actions(infos[i]['available_actions'])
            reformatted_available_actions = "\n".join(f"'{s}'," for s in available_actions)

            if init or self.config.env.history_length <= 0:
                obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                    task_description=self.tasks[i],
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
            else:
                obs = WEBSHOP_TEMPLATE.format(
                    task_description=self.tasks[i],
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    current_observation=text_obs[i],
                    available_actions=reformatted_available_actions
                )
                if len(obs) > 13000:
                    print(f"Warning len(obs)={len(obs)} is too long")
                    obs = WEBSHOP_TEMPLATE_NO_HIS.format(
                        task_description=self.tasks[i],
                        current_observation=text_obs[i],
                        available_actions=reformatted_available_actions
                    )

            postprocess_text_obs.append(obs)

        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            batch_item = total_batch_list[batch_idx][i]
            if batch_item['active_masks']:
                info = total_infos[batch_idx][i]
                won_value = float(info['won'])
                score_value = float(info['task_score'])
                success['success_rate'].append(won_value)
                success['webshop_task_score (not success_rate)'].append(score_value)
                return

def make_envs(config):

                                                 
    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources_per_worker = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)

    if "alfworld" in config.env.env_name.lower():
        from recipe.GraphGPO.alfworld_envs import build_alfworld_envs
        from agent_system.environments.env_package.alfworld import alfworld_projection
        import agent_system.environments.env_package.alfworld as _alf_pkg
        _alf_pkg_dir = os.path.dirname(os.path.abspath(_alf_pkg.__file__))
        if config.env.env_name == 'alfworld/AlfredThorEnv':
            alf_config_path = os.path.join(_alf_pkg_dir, 'configs/config_tw.yaml')
        elif config.env.env_name == 'alfworld/AlfredTWEnv':
            alf_config_path = os.path.join(_alf_pkg_dir, 'configs/config_tw.yaml')
        else:
            raise ValueError(f"Unsupported environment: {config.env.env_name}")

        env_kwargs = {
            'eval_dataset': 'eval_in_distribution',                                                       
        }
        _envs = build_alfworld_envs(alf_config_path, config.env.seed, config.data.train_batch_size, group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        _val_envs = build_alfworld_envs(alf_config_path, config.env.seed + 1000, config.data.val_batch_size, 1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        
        projection_f = partial(alfworld_projection)
        envs = AlfWorldEnvironmentManager(_envs, projection_f, config)
        val_envs = AlfWorldEnvironmentManager(_val_envs, projection_f, config)
        return envs, val_envs
    elif "webshop" in config.env.env_name.lower():
        import agent_system.environments.env_package.webshop as _webshop_mod
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        _webshop_pkg_dir = os.path.dirname(os.path.abspath(_webshop_mod.__file__))
        if config.env.webshop.use_small:
            file_path = os.path.join(_webshop_pkg_dir, 'webshop/data/items_shuffle_1000.json')
            attr_path = os.path.join(_webshop_pkg_dir, 'webshop/data/items_ins_v2_1000.json')
        else:
            file_path = os.path.join(_webshop_pkg_dir, 'webshop/data/items_shuffle.json')
            attr_path = os.path.join(_webshop_pkg_dir, 'webshop/data/items_ins_v2.json')
        env_kwargs = {
                    'observation_mode': config.env.webshop.observation_mode,
                    'num_products': None,
                    'human_goals': config.env.webshop.human_goals,
                    'file_path': file_path,
                    'attr_path': attr_path,
                    'enable_ads': getattr(config.env.webshop, 'enable_ads', False),
                    'ad_density': getattr(config.env.webshop, 'ad_density', 0.3),
                    'max_ads': getattr(config.env.webshop, 'max_ads', 1),
                    }
        projection_f = partial(webshop_projection)
        if not config.trainer.test_only:
            _envs = build_webshop_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
            envs = WebshopEnvironmentManager(_envs, projection_f, config)
        else:
            envs=None
        _val_envs = build_webshop_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_kwargs=env_kwargs, resources_per_worker=resources_per_worker)
        val_envs = WebshopEnvironmentManager(_val_envs, projection_f, config)
        import time
        time.sleep((config.data.train_batch_size * group_n + config.data.val_batch_size) * 0.1)                                
        return envs, val_envs
    else:
        print("Environment not supported")
        exit(1)