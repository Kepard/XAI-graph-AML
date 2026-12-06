"""Wrap IBM's GINe with bidirectional message passing."""

import torch
from torch_geometric.explain.algorithm.utils import clear_masks, set_hetero_masks
from torch_geometric.nn import to_hetero

from vendor.multi_gnn.models import GINe

FORWARD = ("node", "to", "node")
REVERSE = ("node", "rev_to", "node")


class MultiGIN(torch.nn.Module):
    def __init__(self, edge_dim, config):
        super().__init__()
        for option in ("reverse_mp", "ego", "ports"):
            if not config[option]:
                raise ValueError(f"Le premier prototype attend {option}=true.")
        self.edge_dim = edge_dim
        self.config = dict(config)
        base = GINe(
            num_features=2, num_gnn_layers=config["layers"], n_hidden=config["hidden_dim"],
            edge_dim=edge_dim, edge_updates=config["edge_updates"], final_dropout=0.0,
        )
        self.network = to_hetero(base, (["node"], [FORWARD, REVERSE]), aggr="mean")
        self.edge_representations = None
        # Capture the classifier input while preserving IBM's code and weights.
        # The input is concat(h_source, h_destination, h_transaction).
        self.network.get_submodule("mlp.0.node__to__node").register_forward_pre_hook(
            self._capture_readout
        )

    def _capture_readout(self, module, inputs):
        self.edge_representations = inputs[0].detach()

    def forward(self, data, edge_mask=None):
        indices = {FORWARD: data.edge_index, REVERSE: data.edge_index.flip(0)}
        # Clone before modifying attributes to avoid aliasing the original edges.
        reverse_attr = data.edge_attr.clone()
        reverse_attr[:, [2, 3]] = data.edge_attr[:, [3, 2]]
        attributes = {FORWARD: data.edge_attr, REVERSE: reverse_attr}
        if edge_mask is not None:
            if edge_mask.shape != (data.num_edges,):
                raise ValueError("Un poids est requis par transaction physique.")
            # Share one mask across both directions and all layers.
            set_hetero_masks(self.network, {FORWARD: edge_mask, REVERSE: edge_mask},
                             indices, apply_sigmoid=False)
        try:
            return self.network({"node": data.x}, indices, attributes)[FORWARD]
        finally:
            if edge_mask is not None:
                clear_masks(self.network)


def load_model(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = MultiGIN(saved["edge_dim"], saved["model_config"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved
