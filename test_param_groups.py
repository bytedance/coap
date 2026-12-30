import unittest
from types import SimpleNamespace

import torch

from coap_torch.utils.params import setup_params


class ProjectionGroupTest(unittest.TestCase):
    def test_reusing_parameter_groups_keeps_projection_and_options(self):
        config = SimpleNamespace(proj_method="coap", rank=1, restore_state=False,
                                 reproject_factor=1, rank_ratio_matrix=None,
                                 rank_ratio_cnn=None, update_interval=10, scale=1)
        layer = torch.nn.Linear(4, 3)
        params = list(layer.parameters())
        group = {"params": params, "lr": 0.003}
        for _ in range(2):
            groups = setup_params(config, [group])
            self.assertIs(group["params"], params)
            self.assertTrue(all(g["lr"] == group["lr"] for g in groups))
            projected = [p for g in groups if "proj_method" in g for p in g["params"]]
            self.assertEqual(len(projected), 1)
            self.assertIs(projected[0], layer.weight)
