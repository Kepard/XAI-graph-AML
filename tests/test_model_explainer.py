import pytest
import torch

from xai_aml.common import state_fingerprint
from xai_aml.data import collate_contexts
from xai_aml.evaluation import evaluate_context
from xai_aml.explainers.pg_explainer import TransactionPGExplainer, topk_context
from xai_aml.model import MultiGIN


def test_all_one_mask_is_identity_and_has_gradients(context, config):
    model = MultiGIN(context.edge_attr.shape[1], config["model"]).eval()
    original_features = context.edge_attr.clone()
    before = model(context).detach()
    mask = torch.ones(context.num_edges, requires_grad=True)
    masked = model(context, mask)
    torch.testing.assert_close(before, masked, rtol=0, atol=1e-7)
    masked[0, 1].backward()
    assert mask.grad is not None and mask.grad[1:].abs().sum() > 0
    torch.testing.assert_close(context.edge_attr, original_features)
    torch.testing.assert_close(model(context), before)


def test_edge_permutation_and_disjoint_batch_preserve_prediction(context, config):
    model = MultiGIN(context.edge_attr.shape[1], config["model"]).eval()
    before = model(context)[0]
    permutation = torch.tensor([4, 2, 0, 3, 1])
    permuted = context.clone()
    permuted.edge_index = context.edge_index[:, permutation]
    permuted.edge_attr = context.edge_attr[permutation]
    permuted.y = context.y[permutation]
    torch.testing.assert_close(model(permuted)[2], before, rtol=1e-5, atol=1e-7)
    batch, targets = collate_contexts([context, context])
    torch.testing.assert_close(model(batch)[targets], before.expand(2, -1), rtol=1e-5, atol=1e-7)


def test_pg_trains_only_explainer_and_ignores_true_labels(context, config):
    model = MultiGIN(context.edge_attr.shape[1], config["model"]).eval()
    model.requires_grad_(False)
    before = state_fingerprint(model)
    explainer = TransactionPGExplainer(epochs=2)
    loss = explainer.fit_step(0, model, context)
    weights = {k: v.clone() for k, v in explainer.state_dict().items()}
    loss2 = explainer.fit_step(1, model, context)
    assert torch.isfinite(torch.tensor([loss, loss2])).all()
    assert any(not torch.equal(weights[k], v) for k, v in explainer.state_dict().items())
    assert before == state_fingerprint(model)
    scores = explainer.score(model, context)
    assert scores.shape == (context.num_edges,) and scores[0] == 1
    changed_labels = context.clone()
    changed_labels.y = 1 - context.y
    torch.testing.assert_close(scores, explainer.score(model, changed_labels))
    assert 0 not in topk_context(scores, 0, 2)
    assert len(topk_context(scores, 0, 2)) == 2


def test_mask_couples_both_directions_and_is_cleared(context, config):
    from torch_geometric.nn import MessagePassing
    model = MultiGIN(context.edge_attr.shape[1], config["model"]).eval()
    seen = []
    def inspect_mask(module, inputs):
        if isinstance(module, MessagePassing):
            seen.append(module._edge_mask)
    hooks = [m.register_forward_pre_hook(inspect_mask) for m in model.modules()
             if isinstance(m, MessagePassing)]
    mask = torch.tensor([1., 0.2, 0.3, 0.4, 0.5])
    model(context, mask)
    for hook in hooks:
        hook.remove()
    assert len(seen) == 2 * config["model"]["layers"]
    assert all(torch.equal(value, mask) for value in seen)
    assert all(m._edge_mask is None for m in model.modules() if isinstance(m, MessagePassing))


def test_empty_and_full_context_have_expected_metric_boundaries(context, config):
    model = MultiGIN(context.edge_attr.shape[1], config["model"]).eval()
    empty = evaluate_context(model, context, [], random_repeats=2)
    assert empty["comprehensiveness"] == 0
    assert empty["p_illicit_keep"] == empty["p_illicit_target_only"]
    assert empty["random_comprehensiveness_mean"] == 0
    full = evaluate_context(model, context, list(range(1, context.num_edges)), random_repeats=2)
    assert full["sufficiency_gap"] == 0
    assert full["p_illicit_remove"] == full["p_illicit_target_only"]

    isolated = context.clone()
    isolated.edge_index = context.edge_index[:, :1]
    isolated.edge_attr = context.edge_attr[:1]
    isolated.y = context.y[:1]
    isolated.x = context.x[:2]
    metrics = evaluate_context(model, isolated, [], random_repeats=2)
    assert metrics["available_context_edges"] == 0
    assert metrics["sufficiency_gap"] == metrics["comprehensiveness"] == 0
    assert metrics["class_preserved"]


def test_pg_requires_frozen_predictor(context, config):
    model = MultiGIN(context.edge_attr.shape[1], config["model"]).eval()
    with pytest.raises(ValueError, match="Freeze the detector"):
        TransactionPGExplainer(epochs=1).fit_step(0, model, context)
