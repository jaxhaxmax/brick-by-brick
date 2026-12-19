import re

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")



def extract_number(text):
    found = NUMBER.findall(text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def calculate_reward(response, ground_truth):
    target = ground_truth.split("####")[-1].strip().replace(",", "")
    try:
        target = float(target)
    except ValueError:
        return 0.0
    predicted = extract_number(response)
    if predicted is None:
        return 0.0
    return 1.0 if abs(predicted - target) < 1e-4 else 0.0