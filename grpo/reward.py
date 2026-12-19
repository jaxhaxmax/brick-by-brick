import re

NUMBER=re.compile(r"-?\d[\d,]*\.?\d*")

def extract_number(response):
    found=NUMBER.findall(response)
    if not found:
        return None
    try:
        return float(found[-1].replace(",",""))
    except ValueError:
        return None


def calculate_reward(response,ground_truth):
    target=ground_truth.split("####")[-1].strip().replace(",","")
    try:
        target=float(target)
    except ValueError:
        return 0.0
    prediction=extract_number(response)
    if prediction is None:
        return 0.0
    if abs(prediction-target)<1e-4:
        return 1.0
    else:
        return 0.0
