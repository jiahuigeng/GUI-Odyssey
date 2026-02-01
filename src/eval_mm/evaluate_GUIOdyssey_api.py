import argparse
import json
import os
import sys
import random
import time
from tqdm import tqdm
import warnings
import numpy as np
import base64
import requests
import re

current_path = os.path.abspath(__file__)
DATA_DIR = os.path.dirname(os.path.dirname(os.path.dirname(current_path)))
sys.path.append(os.path.join(DATA_DIR, 'OdysseyAgent'))
sys.path.append(os.path.join(DATA_DIR, 'src'))

try:
    from api_resources import openai_api_key
except ImportError:
    openai_api_key = None
from GUIOdyssey_action_matching import action_matching

warnings.filterwarnings("ignore")

# Define dataset collections (same as original script)
ds_collections = {
    'high_app_split': {
        'test': '../data/test_anno/high_app_split.json',
        'metric': 'macro'
    },
    'high_device_split': {
        'test': '../data/test_anno/high_device_split.json',
        'metric': 'macro'
    },
    'high_random_split': {
        'test': '../data/test_anno/high_random_split.json',
        'metric': 'micro'
    },
    'high_task_split': {
        'test': '../data/test_anno/high_task_split.json',
        'metric': 'macro'
    },
    'low_app_split': {
        'test': '../data/test_anno/low_app_split.json',
        'metric': 'macro'
    },
    'low_device_split': {
        'test': '../data/test_anno/low_device_split.json',
        'metric': 'macro'
    },
    'low_random_split': {
        'test': '../data/test_anno/low_random_split.json',
        'metric': 'micro'
    },
    'low_task_split': {
        'test': '../data/test_anno/low_task_split.json',
        'metric': 'macro'
    }
}

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def simple_decode(gt):
    gts = gt.split(':')
    gt_action = gts[0].strip()
    if len(gts) > 1:
        action = gt_action
        info = gts[1].strip()
        if action in ['CLICK', "LONG_PRESS"]:
            try:
                info = eval(info)
            except:
                pass 
    else:
        action = gt_action
        info = ""
    return {"action": action, "info": info}

def check_SR(eval_dict):
    episode_dict = {}
    steps_map = {}
    for data in eval_dict:
        if 'img' in data: img = data['img']
        elif 'image' in data: img = data['image']
        else: 
            # Fallback extraction if image path isn't directly available
            # This logic might need adjustment depending on how 'question' is formatted in the API version
            try:
                img = data['question'].split('</img>')[0].split('<img>')[1]
            except:
                img = "unknown_image"
        
        img = os.path.basename(img)
        tail = img.split('_')[-1]
        episode = img.replace(f'_{tail}', '')
        if episode not in episode_dict: 
            episode_dict[episode] = []
        else: 
            # In API version we might process sequentially so this check might be less critical or need adjustment
            pass 
        
        info = data['is_correct']
        episode_dict[episode].append(info)
        if 'more_info' in data and 'step_length' in data['more_info']:
             steps_map[episode] = data['more_info']['step_length']
        
    cnt, tot = 0, 0
    for k, v in episode_dict.items():
        if k not in steps_map:
            continue
        if len(v) != steps_map[k]:
            # print(f'step length of {k} does not match. Expected {steps_map[k]}, got {len(v)}')
            # For API evaluation, we might skip some or have failures, so just logging is enough
            continue
            
        tot += 1
        v = list(set(v))
        if len(v) == 1 and v[0] == 'yes':
            cnt += 1
    
    if tot == 0: SR = 0
    else: SR = round(cnt / tot * 100, 2)
    print(f'total episode: {tot}, successful episode: {cnt}, SR: {SR}')
    return cnt, tot, SR

def stat_result(eval_dict, metric):
    text_correct = sum([1 for _ in eval_dict if _['info'] == 'type_correct'])
    type_correct = sum([1 for _ in eval_dict if _['info'] != 'action_fail'])
    text_total = sum([1 for _ in eval_dict if _['info'].startswith('type_')])
    
    # Avoid division by zero
    if len(eval_dict) == 0:
        return {'AMS': 0, 'SR': 0, 'total': 0}

    if metric == 'macro':
        action_correct = sum([1 for _ in eval_dict if _['is_correct'] == 'yes'])
        AMS = round(action_correct / len(eval_dict) * 100, 2)
        SR_cnt, SR_tot, SR = check_SR(eval_dict)
    elif metric == 'micro':
        task_cate_dict = {}
        acc_list = []
        SR_list = []
        for sample in eval_dict:
            cat = sample['more_info']['category']
            if cat not in task_cate_dict:
                task_cate_dict[cat] = []
            task_cate_dict[cat].append(sample)
        # assert len(task_cate_dict) == 6 # Might not be true for small subsets
        for k, v in task_cate_dict.items():
            SR_cnt, SR_tot, SR = check_SR(v)
            SR_list.append((SR))
            acc = round(sum([1 for x in v if x['is_correct'] == 'yes']) / len(v) * 100, 2)
            acc_list.append(acc)
            print(f'category: {k}, AMS: {acc}, SR: {SR}')
        
        AMS = np.round(np.mean(acc_list), 2) if acc_list else 0
        SR = np.round(np.mean(SR_list), 2) if SR_list else 0
        
    else:
        raise ValueError(f'No metric {metric} found.')
    
    info = {
        'AMS': AMS,
        'SR': SR,
        'total': len(eval_dict),
        'action_type': '{} / {} = {:.2f}'.format(type_correct, len(eval_dict), type_correct / len(eval_dict) * 100),
        'text': '{} / {} = {:.2f}'.format(text_correct, text_total, text_correct / text_total * 100) if text_total > 0 else "0/0",
    }
        
    print(info)
    return info

def action_matching_evaluation(pred_output, metric='macro'):
    eval_dict = []
    for idx, sample in enumerate(pred_output):
        question, pred, gt, more_info = sample['question'], sample['pred'], sample['gt'], sample['more_info']
        sample_eval_dict = {'question': question, 'pred': str(pred), 'gt': str(gt), 'more_info': more_info, 'image': sample.get('image', '')}
        sam2_bbox = more_info.get('sam2_bbox', None)
        
        gt_simple_info = simple_decode(gt)
        gt_action = gt_simple_info['action']
        gt_info = gt_simple_info['info']
        
        try:
            pred_simple_info = simple_decode(pred)
            pred_action = pred_simple_info['action']
            pred_info = pred_simple_info['info']
        except:
            print('eval err:', idx, pred)
            log_info = {'is_correct': 'no', 'info': 'invalid'}
            sample_eval_dict.update(log_info)
            eval_dict.append(sample_eval_dict)
            continue
        
        try:
            check_match = action_matching(pred_action, pred_info, gt_action, gt_info, sam2_bbox)
        except Exception as exc:
            print('eval err:', gt, pred, exc)
            check_match = {'is_correct': 'no', 'info': 'invalid'}

        sample_eval_dict.update(check_match)
        eval_dict.append(sample_eval_dict)
        
    
    info = stat_result(eval_dict, metric)
    metrics = {"info": info, "pred": eval_dict}
    return metrics


def call_openai_api(model, messages, api_key, base_url=None):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }
    
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 300,
        "temperature": 0.0 # Greedy decoding for reproducibility
    }
    
    url = "https://api.openai.com/v1/chat/completions"
    if base_url:
        url = f"{base_url}/chat/completions"
        
    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']
    except Exception as e:
        print(f"API Call Error: {e}")
        return None

def construct_prompt(item, his_len, image_history=True):
    # Constructing prompt for OpenAI/Gemini models
    # We will use a sequence of messages
    
    messages = []
    
    # System prompt
    system_prompt = (
        "You are an agent for GUI navigation. Your task is to provide the next action based on the screen and instructions. "
        "Output ONLY the command-style action. Do not include any explanations or extra text. "
        "Examples of valid actions:\n"
        "CLICK: (500, 300)\n"
        "SCROLL: (100, 100) -> (100, 500)\n"
        "TYPE: \"hello world\"\n"
        "PRESS_HOME\n"
        "PRESS_BACK\n"
        "PRESS_ENTER\n"
        "WAIT\n"
        "STOP"
    )
    messages.append({"role": "system", "content": system_prompt})

    # History
    history_action = eval(item['history_action'])
    history_screenshot = eval(item['history_screenshot'])
    
    # Fix history screenshot paths as well
    fixed_history_screenshots = []
    for img_path in history_screenshot:
        if not os.path.exists(img_path):
             if 'GUI-Odyssey' in img_path:
                relative_part = img_path.split('GUI-Odyssey/')[-1]
                new_path = os.path.join(DATA_DIR, relative_part)
                if os.path.exists(new_path):
                    fixed_history_screenshots.append(new_path)
                else:
                    filename = os.path.basename(img_path)
                    subset_dir = os.path.join(DATA_DIR, 'data', 'screenshots_subset')
                    if os.path.exists(os.path.join(subset_dir, filename)):
                        fixed_history_screenshots.append(os.path.join(subset_dir, filename))
                    else:
                        fixed_history_screenshots.append(os.path.join(DATA_DIR, 'data', 'screenshots', 'screenshots', filename))
             else:
                 fixed_history_screenshots.append(img_path) # keep original if we can't fix
        else:
            fixed_history_screenshots.append(img_path)
            
    history_screenshot = fixed_history_screenshots
    
    # Add history if available and requested
    if image_history and len(history_action) > 0:
        start_idx = max(0, len(history_action) - his_len)
        for i in range(start_idx, len(history_action)):
            # History User Message (Screenshot + Instruction if we had it, but here we only have actions/screenshots history)
            # To simplify for history, we just show the screenshot and the action taken.
            
            # Note: The original format converter puts history in a text block.
            # For GPT-4o, we can provide images interleaved.
            
            img_path = history_screenshot[i]
            if os.path.exists(img_path):
                base64_image = encode_image(img_path)
                content = [
                    {"type": "text", "text": f"Step {i+1} Screenshot:"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                    {"type": "text", "text": f"Action taken: {history_action[i]}"}
                ]
                messages.append({"role": "user", "content": content})
                messages.append({"role": "assistant", "content": "Confirmed."}) # Dummy response to maintain conversation flow if needed, or just append to user.
                # Actually, standard chat format is usually User -> Assistant. 
                # Let's keep it simple: Just put history in the context of the final turn or as previous turns.
            else:
                messages.append({"role": "user", "content": f"Step {i+1} Action taken: {history_action[i]} (Screenshot missing)"})
                messages.append({"role": "assistant", "content": "Ok"})

    # Current Turn
    current_img_path = item['image']
    
    # Fix path if it points to a non-existent absolute path from another machine
    if not os.path.exists(current_img_path):
        # Try to find relative to project root
        # Assuming format .../GUI-Odyssey/data/screenshots/...
        if 'GUI-Odyssey' in current_img_path:
            relative_part = current_img_path.split('GUI-Odyssey/')[-1]
            # Try connecting with current project root
            # DATA_DIR is /home/x_jiage/jiage/GUI-Odyssey
            new_path = os.path.join(DATA_DIR, relative_part)
            if os.path.exists(new_path):
                current_img_path = new_path
            else:
                # Try relative to current script (src/eval_mm/...) -> ../../data
                # If relative_part starts with data/
                potential_path = os.path.join(DATA_DIR, relative_part) # same as above
                if not os.path.exists(potential_path):
                     # fallback: try just using the filename in data/screenshots
                     # Check if subset directory exists and use it if available
                     filename = os.path.basename(current_img_path)
                     subset_dir = os.path.join(DATA_DIR, 'data', 'screenshots_subset')
                     if os.path.exists(os.path.join(subset_dir, filename)):
                         current_img_path = os.path.join(subset_dir, filename)
                     else:
                         # Fallback to original logic
                         current_img_path = os.path.join(DATA_DIR, 'data', 'screenshots', 'screenshots', filename)


    instruction = item['question']
    
    current_content = []
    # Make the instruction very explicit about NOT including placeholders
    current_content.append({"type": "text", "text": f"Instruction: {instruction}\nIMPORTANT: Return ONLY the executable action string (e.g., 'CLICK: (x, y)'). Do NOT repeat the example format with placeholders."})
    
    if os.path.exists(current_img_path):
        base64_image = encode_image(current_img_path)
        current_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}})
    
    messages.append({"role": "user", "content": current_content})
    
    return messages

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='gpt-4o-mini')
    parser.add_argument('--dataset', type=str, default='random_split')
    parser.add_argument('--output-path', type=str, default='output_res_api')
    parser.add_argument('--image-history', type=str, default='yes')
    parser.add_argument('--his_len', type=int, default=4)
    parser.add_argument('--api-key', type=str, default=None, help="OpenAI API Key")
    parser.add_argument('--base-url', type=str, default=None, help="Custom Base URL for API")
    parser.add_argument('--limit', type=int, default=200, help="Limit number of samples for testing (default: 200)")
    
    args = parser.parse_args()
    
    if args.api_key is None:
        if openai_api_key is not None:
            args.api_key = openai_api_key
        else:
            raise ValueError("API Key is required. Please provide it via --api-key argument or in api_resources.py")

    
    if args.image_history == 'no':
        IMAGE_HISTORY = False
    else:
        IMAGE_HISTORY = True

    print(f"Evaluating model: {args.model}")
    print(f"Dataset: {args.dataset}")
    
    # Load Dataset
    datapath = ds_collections[args.dataset]['test']
    print(f"Loading data from {datapath}")
    
    # Resolve relative path correctly
    # DATA_DIR is already defined at the top of the file: os.path.dirname(os.path.dirname(os.path.dirname(current_path)))
    # datapath from ds_collections is relative to src/eval_mm (e.g., ../data/test_anno/...)
    
    # We should join DATA_DIR with the path relative to the root of the repo if possible,
    # or just fix the relative path resolution from this script location.
    
    # datapath is '../data/test_anno/high_random_split.json' relative to 'src/eval_mm'
    # So abspath(dirname(__file__) + datapath) should work IF the directory structure matches.
    
    abs_datapath = os.path.abspath(os.path.join(os.path.dirname(__file__), datapath))
    
    if not os.path.exists(abs_datapath):
        # Fallback: try to find it relative to DATA_DIR
        # datapath is like '../data/test_anno/...' which means sibling of src/eval_mm
        # If we are in src/eval_mm, .. is src. ../data is src/data (Wrong)
        # The structure is:
        # GUI-Odyssey/
        #   data/
        #   src/
        #     eval_mm/
        
        # So '../data' from 'src/eval_mm' lands in 'src/data' which doesn't exist.
        # It should be '../../data'.
        
        # Let's try to construct it from DATA_DIR (which is GUI-Odyssey root)
        # remove '../' prefix
        clean_path = datapath.replace('../', '')
        abs_datapath = os.path.join(DATA_DIR, clean_path)
        
    print(f"Resolved absolute data path: {abs_datapath}")
    
    with open(abs_datapath, 'r') as f:
        data = json.load(f)
    
    if args.limit > 0:
        data = data[:args.limit]
        print(f"Limiting to {args.limit} samples")
        
    outputs = []
    
    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)
    
    for item in tqdm(data):
        messages = construct_prompt(item, args.his_len, IMAGE_HISTORY)
        
        try:
            response = call_openai_api(args.model, messages, args.api_key, args.base_url)
        except Exception as e:
            print(f"Error calling API: {e}")
            response = "Error"
            
        if response is None:
            response = "Error"
            
        # Clean response (sometimes models add markdown code blocks)
        response = response.replace("```json", "").replace("```", "").strip()
        
        # Heuristic post-processing to clean up common model chatter
        # If the response contains "CLICK:", "SCROLL:", "TYPE:", "PRESS_HOME", etc., try to extract just that line or part
        # Many models like to say "Based on the image, I will CLICK: ..."
        
        action_keywords = ["CLICK", "SCROLL", "TYPE", "PRESS_HOME", "PRESS_BACK", "PRESS_ENTER", "WAIT", "STOP"]
        
        # Check if response has multiple lines
        lines = response.split('\n')
        extracted_action = response # Default to original if no better extraction found
        
        # Strategy 1: Look for a line that starts with a keyword
        for line in lines:
            line = line.strip()
            for kw in action_keywords:
                if line.startswith(kw) or line.startswith(f"{kw}:"):
                    extracted_action = line
                    break
            else:
                continue
            break
        
        # Strategy 2: If strategy 1 didn't find a clean start, look for the keyword inside the text
        # and take everything from there.
        if extracted_action == response:
             for kw in action_keywords:
                 if kw in response:
                     # Find the index of the keyword
                     idx = response.find(kw)
                     # Take from keyword to end of line
                     potential_action = response[idx:].split('\n')[0].strip()
                     # Basic validation: it should look like an action
                     if len(potential_action) < 200: # sanity check length
                         extracted_action = potential_action
                         break
        
        # Final cleanup of the extracted action
        extracted_action = extracted_action.strip()
        
        # Regex extraction to handle cases where model outputs valid action followed by noise
        # e.g., "CLICK: (100, 200) // Click button" -> "CLICK: (100, 200)"
        
        # Patterns for common actions
        patterns = [
            r"(CLICK:\s*\(\s*\d+\s*,\s*\d+\s*\))",
            r"(SCROLL:\s*\(\s*\d+\s*,\s*\d+\s*\)\s*->\s*\(\s*\d+\s*,\s*\d+\s*\))",
            r"(TYPE:\s*\".*?\")", # Non-greedy match for quoted string
            r"(PRESS_HOME)",
            r"(PRESS_BACK)",
            r"(PRESS_ENTER)",
            r"(WAIT)",
            r"(STOP)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, extracted_action)
            if match:
                extracted_action = match.group(1)
                break
        
        # Remove trailing periods if they look like sentence endings rather than part of the command
        if extracted_action.endswith('.') and not extracted_action.endswith(').') and not extracted_action.endswith('"'):
             extracted_action = extracted_action[:-1]

        outputs.append({
            'question': item['question'],
            'pred': extracted_action,
            'gt': item['answer'],
            'more_info': {
                'category': item.get('category', 'unknown'),
                'step_length': item.get('step_length', 0),
                'sam2_bbox': item.get('sam2_bbox', None)
            },
            'image': item['image']
        })
        
        # Optional: Save intermediate results
        # if len(outputs) % 10 == 0:
        #     pass

    # Evaluate
    metric = ds_collections[args.dataset]['metric']
    metrics = action_matching_evaluation(outputs, metric=metric)
    
    # Save results
    output_file = os.path.join(args.output_path, f"{args.model}_{args.dataset}_results.json")
    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"Results saved to {output_file}")

if __name__ == '__main__':
    main()
