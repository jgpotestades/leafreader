from behave import given, when, then
from app_pc import parse_3class_predictions, DEFAULT_CLASSES

@given('a set of DenseNet-201 probabilities for Black Leaf Spot {bls:f}, Healthy {h:f}, and Leaf Miner {lm:f}')
def step_impl(context, bls, h, lm):
    context.raw_preds = [bls, h, lm]

@when('the system evaluates the 3-class diagnostic output')
def step_impl(context):
    context.top_label, context.top_conf, context.scores = parse_3class_predictions(context.raw_preds, DEFAULT_CLASSES)

@then('the primary classification should be "{expected_class}" at {expected_pct:f}%')
def step_impl(context, expected_class, expected_pct):
    assert context.top_label == expected_class
    assert abs(context.top_conf - expected_pct) < 0.01