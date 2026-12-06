"""Build M1's feature matrix from encoded transactions and Cypher descriptors.

Use the same training-fitted transaction encoding as M2. Exclude labels,
identifiers, and pattern ground truth.
"""

import numpy as np

from xai_aml.descriptors import DESCRIPTORS

# Graph features occupy the IBM port columns in edge_attr, after time and amount.
PORT_COLUMNS = (2, 3)


def feature_matrix(graph, indices, feature_names, descriptors=None, ports=True):
    """Features des transactions `indices` du graphe ; descripteurs joints par `tx_id`."""
    keep = [i for i in range(graph.edge_attr.shape[1]) if ports or i not in PORT_COLUMNS]
    matrix = graph.edge_attr[indices][:, keep].numpy().astype(np.float64)
    names = [feature_names[i] for i in keep]
    if descriptors is not None:
        tx_ids = [graph.tx_ids[int(i)] for i in indices]
        values = descriptors.set_index("tx_id").loc[tx_ids, DESCRIPTORS].to_numpy(np.float64)
        matrix = np.column_stack([matrix, values])
        names = names + DESCRIPTORS
    return matrix, names
