import re
import json
import os
from tqdm import tqdm
import argparse
from typing import Union, Tuple, List, Iterable
from nltk.translate.bleu_score import sentence_bleu
import openai
from utils import OpenAIModel
# these functions are heavily influenced by the HF squad_metrics.py script
def normalize_text(s):
    """Removing articles and punctuation, and standardizing whitespace are all typical text processing steps."""
    import string, re

    def remove_articles(text):
        regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
        return re.sub(regex, " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_exact_match(prediction, truth):
    return int(normalize_text(prediction) == normalize_text(truth))
    # return prediction == truth

def compute_f1(prediction, truth):
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()
    
    # if either the prediction or the truth is no-answer then f1 = 1 if they agree, 0 otherwise
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return int(pred_tokens == truth_tokens)
    
    common_tokens = set(pred_tokens) & set(truth_tokens)
    
    # if there are no common tokens then f1 = 0
    if len(common_tokens) == 0:
        return 0
    
    prec = len(common_tokens) / len(pred_tokens)
    rec = len(common_tokens) / len(truth_tokens)
    
    return 2 * (prec * rec) / (prec + rec)

def get_overlap(candidate_list: Iterable, reference_list: Iterable) -> int:
    candidate_set = set(candidate_list)
    reference_set = set(reference_list)

    overlap_list = None
    if len(candidate_list) < len(reference_list):
        overlap_list = [word for word in candidate_list if word in reference_set]
    else:
        overlap_list = [word for word in reference_list if word in candidate_set]

    return overlap_list
def words_to_bigrams(text: List[str]) -> List[str]:
    return [f"{text[i]} {text[i+1]}" for i in range(len(text) - 1)]

def get_dp_matrix(text1: str, text2: str) -> List[List[int]]:
    words1 = text1.split()
    words2 = text2.split()
    m, n = len(words1), len(words2)

    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # word matches
            if words1[i - 1] == words2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            # word doesn't match
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    return dp

def find_longest_common_subsequence(text1: str, text2: str) -> List[str]:
    word1 = text1.split()
    word2 = text2.split()

    dp = get_dp_matrix(text1, text2)

    lcs = []
    i = len(word1)
    j = len(word2)

    while i > 0 and j > 0:
        # Word matches
        if word1[i-1] == word2[j-1]:
            lcs.append(word1[i-1])
            i -= 1
            j -= 1
        # Word doesn't match & left cell > top cell
        elif dp[i-1][j] > dp[i][j-1]:
                i -= 1
        # Word doesn't match & top cell > left cell
        else:
            j -= 1

    lcs.reverse()
    return lcs

def precision_calculation(overlap_count: int, candidate_count: int) -> Union[int, float]:
    if candidate_count == 0:
        return 0
    return overlap_count / candidate_count


def recall_calculation(overlap_count: int, reference_count: int) -> Union[int, float]:
    if reference_count == 0:
        return 0
    return overlap_count / reference_count


def f_measure_calculation(precision: float, recall: float) -> Union[int, float]:
    if precision == 0 or recall == 0:
        return 0
    return (2 * precision * recall) / (precision + recall)


def rouge_calculation(overlap_count: int, candidate_count: int, reference_count: int) -> Tuple[Union[int, float]]:
    """
    Calculate the ROUGE score for a given candidate text and a reference text.

    Args:
    overlap_count (int): The number of overlapping words between the candidate text and the reference text.
    candidate_count (int): The number of words in the candidate text.
    reference_count (int): The number of words in the reference text.

    Returns:
    A tuple of three values: precision, recall, and f-measure. The values are of type float.
    """
    precision = precision_calculation(overlap_count, candidate_count)
    recall = recall_calculation(overlap_count, reference_count)
    f_measure = f_measure_calculation(precision, recall)

    return f_measure


def rouge1(candidate_text: str, reference_text: str) -> Tuple[Union[int, float]]:
    candidate_text = candidate_text.split()
    reference_text = reference_text.split()

    len_cndt = len(candidate_text)
    len_ref = len(reference_text)
    
    overlap_count = len(get_overlap(candidate_text, reference_text))

    return rouge_calculation(overlap_count, len_cndt, len_ref)


def rouge2(candidate_text: str, reference_text: str) -> Tuple[Union[int, float]]:
    candidate_bigrams = words_to_bigrams(candidate_text.split())
    reference_bigrams = words_to_bigrams(reference_text.split())

    len_cndt = len(candidate_bigrams)
    len_ref = len(reference_bigrams)
    
    overlap_count = len(get_overlap(candidate_bigrams, reference_bigrams))

    return rouge_calculation(overlap_count, len_cndt, len_ref)


def rouge_l(candidate_text: str, reference_text: str) -> Tuple[Union[int, float]]: 
    len_cndt = len(candidate_text.split())
    len_ref = len(reference_text.split())
    len_lcs = len(find_longest_common_subsequence(candidate_text, reference_text))

    return rouge_calculation(len_lcs, len_cndt, len_ref)

def compute_bleu(prediction, truth):
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(truth).split()

    return sentence_bleu([truth_tokens], pred_tokens)
def evaluate_sample(prediction, answer):
    # em_score = max((compute_exact_match(prediction, answer)) for answer in gold_answers)
    f1_score = compute_f1(prediction, answer)
    bleu_score = compute_bleu(prediction, answer)
    rouge1_score = rouge1(prediction, answer)
    rouge2_score = rouge2(prediction, answer)
    rouge_l_score = rouge_l(prediction, answer)
    return f1_score, bleu_score, rouge1_score, rouge2_score, rouge_l_score

def get_choice(answer_str):
    choices = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'A)', 'B)', 'C)', 'D)', 'E)', 'F)', 'G)', 'H)', 
               'A.', 'B.', 'C.', 'D.', 'E.', 'F.', 'G.', 'H.']
    for c in choices:
        if answer_str.startswith(c):
            return c.replace(')', '')

    if answer_str.startswith(':'):
       return answer_str.replace(':', '').replace('.', '').strip()
    return None

def evaluate_QA(QA_results):
    total_em = 0.0
    count = 0
    for sample in QA_results:
        gold_answer = sample['answer'].replace('(', '').replace(')', '').strip()
        answer_str = sample['predicted_answer'].strip() if sample['predicted_answer'] is not None else ''
        prediction = get_choice(answer_str)

        indicators = ['the correct option is', 'the correct answer is', 
                      'The correct answer is', 'The correct option is',
                      'Thus, the answer is']
        if prediction is None:
            for indicator in indicators:
                if answer_str.find(indicator)>=0:
                    answer_str = answer_str.split(indicator)[1].strip()
                    prediction = get_choice(answer_str)
                    break

        # if prediction is None:
        #     print(answer_str)
        # print(f"prediction: {prediction} \t gold_answers: {gold_answer} \t match: {prediction == gold_answer}")
        
        em_score = 1.0 if prediction == gold_answer else 0.0
        total_em += em_score
        count += 1
    
    avg_em = total_em / count
    # print(f"Accuracy: {avg_em}")
    return avg_em

def full_evaluation(result_file):
    with open(result_file, 'r') as f:
        all_samples = json.load(f)

    executable_samples = [sample for sample in all_samples if sample['flag'] == 'success']
    print(f"Overall accuracy: {evaluate_QA(all_samples)}")
    print(f'Executable rate (Exe_Rate): {len(executable_samples)/len(all_samples)}')
    print(f"Executable accuracy (Exe_Acc): {evaluate_QA(executable_samples)}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str)
    parser.add_argument("--model_name", type=str, default='text-davinci-003')
    parser.add_argument("--split", type=str, default='dev')
    parser.add_argument("--backup", type=str, default='random')
    parser.add_argument('--api_key', type=str)
    parser.add_argument('--stop_words', type=str, default='------')
    parser.add_argument('--max_new_tokens', type=int, default=1024)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    os.environ["OPENAI_API_KEY"] = args.api_key
    openai.api_key = os.environ["OPENAI_API_KEY"]
    openai_api = OpenAIModel(args.model_name, args.stop_words, args.max_new_tokens)

    result_path = f'./outputs/logic_programs/self-refine-0_{args.dataset_name}_{args.split}_{args.model_name}.json'
    # result_file = os.path.join(result_path, f'{args.dataset_name}_{args.split}_{args.model_name}_backup-{args.backup}.json')
    # evaluate_QA(result_file)
    with open(result_path, 'r', encoding='utf-8') as f:
        program_results = json.load(f)
    
    with open('./data/NarativeQA/test.json', 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    scores = []
    for sample in tqdm(dataset):
        id = sample['id']
        answer = sample['answer']

        predicted_answers = []
        correct_answer = ''
        reasoning = ''
        paragraph_idxs = []
        if str(id) not in program_results:
            scores.append(evaluate_sample(correct_answer, answer))
            continue
        for j in range(len(program_results[str(id)])):
            for predicted_answer in program_results[str(id)][j]['predicted_answers']:
                if predicted_answer != '' and predicted_answer != 'unknown':
                    predicted_answers.append(predicted_answer)
                    if j not in paragraph_idxs:
                        paragraph_idxs.append(j)
            
        if len(predicted_answers) > 2:
            with open('./models/prompts/custom/judge-candidate-answers.txt', 'r', encoding='utf-8') as f:
                prompt = f.read()
            question = sample['question']
            paragraphs = sample['summary'].split('\n')
            paragraphs = [paragraphs[k] for k in paragraph_idxs]
            full_prompt = prompt.replace('[[QUESTION]]', question).replace('[[CANDIDATE_ANSWERS]]', '\n'.join(predicted_answers)).replace('[[PARAGRAPH]]', '\n\n'.join(paragraphs))
            
            mode = None
            result = openai_api.generate(full_prompt).strip()
            lines = result.splitlines()
            for line in lines:
                line = line.strip()
                if line == "Correct answer:":
                    mode = "correct"
                    continue
                elif line == "Reasoning:":
                    mode = "reasoning"
                    continue

                if mode == "correct" and line:
                    line = re.sub(r'\([^)]*\)', '', line)  # Remove parentheses and their content
                    line = re.sub(r'\s+', ' ', line).strip()
                    print('correct_answer: ', line)
                    correct_answer = line
                elif mode == "reasoning" and line:
                    reasoning += line + " "

        if len(predicted_answers) == 1:
            correct_answer = predicted_answers[0]
        scores.append(evaluate_sample(correct_answer, answer))
    
    columns = list(zip(*scores))
    averages = [sum(col) / len(col) for col in columns]
    print(averages)
    


        

    # full_evaluation(result_file)