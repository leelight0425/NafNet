"""Run with python -m unittest discover -s tests -p test_psf_ablation.py."""
import unittest
from pathlib import Path

import torch

from basicsr.models.archs import define_network
from basicsr.models.archs.psf_condition import centroids, recenter_kernels
from basicsr.utils.options import parse


ROOT = Path(__file__).resolve().parents[1]


def configs(phase):
    folder = ROOT / f'options/{phase}/DIV2K/PSF_Ablation'
    return sorted(folder.glob('*.yml'))


def sample_kernel():
    k = torch.zeros(1, 3, 31, 31)
    k[0, 0, 14, 17] = 2.
    k[0, 1, 15, 15] = 1.
    k[0, 2, 16, 13] = 0.5
    return k


class TestPSFAblation(unittest.TestCase):
    def test_recenter(self):
        kernel = sample_kernel()
        kernel /= kernel.sum((-2, -1), keepdim=True)
        centers = centroids(kernel)
        expected = torch.tensor([[[2., -1.], [0., 0.], [-2., 1.]]])
        torch.testing.assert_close(centers, expected)
        aligned = recenter_kernels(kernel, centers)
        torch.testing.assert_close(aligned, kernel[:, 1:2].expand_as(kernel),
                                   atol=1e-5, rtol=0)

    def test_train_test_pairs(self):
        train, test = configs('train'), configs('test')
        self.assertEqual((len(train), len(test)), (8, 8))
        names = set()
        for group, a, b in zip('ABCDEFGH', train, test):
            with self.subTest(group=group):
                self.assertEqual(a.name, b.name)
                self.assertEqual(a.name[0], group)
                opt = parse(str(a))
                ev = parse(str(b), is_train=False)
                names.update([opt['name'], ev['name']])
                self.assertEqual(opt['network_g'], ev['network_g'])
                self.assertEqual(Path(opt['path']['models']) / 'net_g_latest.pth',
                                 ROOT / ev['path']['pretrain_network_g'])
                self.check_network(group, opt['network_g'])
        self.assertEqual(len(names), 16)

    def check_network(self, group, network):
        cfg = network['psf_condition']
        self.assertEqual(cfg['enabled'], group != 'A')
        self.assertEqual(cfg['encoding'] == 'rgb', group in 'CDFGH')
        self.assertEqual(cfg['use_shift'], group in 'DGH')
        self.assertEqual(cfg['recenter'], group == 'H')
        self.assertEqual(cfg['injection'] == 'film', group in 'EFGH')
        network.update(width=8, enc_blk_nums=[1] * 4)
        net = define_network(network)
        cond = net.condition
        kernel = sample_kernel()
        image = torch.rand(1, 5, 32, 48)
        if group in 'DGH':
            inputs = []
            hook = cond.fusion[0].register_forward_pre_hook(
                lambda layer, args: inputs.append(args[0].detach()))
            cond.prepare(image, kernel)
            hook.remove()
            torch.testing.assert_close(inputs[0][0, -6:-2],
                                       torch.tensor([2., -1., -2., 1.]))
            torch.testing.assert_close(inputs[0][:, -2:],
                                       image[:, 3:5].mean((-2, -1)))
        result = net(image, kernel=kernel if group != 'A' else None)
        self.assertEqual(tuple(result.shape), (1, 3, 32, 48))
        self.assertTrue(result.isfinite().all())
        result.mean().backward()
        if group in 'EFGH':
            self.assertEqual(list(cond.films), cfg['film_stages'])
            for head in cond.films.values():
                self.assertEqual(head.affine.weight.count_nonzero(), 0)
                self.assertGreater(head.affine.weight.grad.abs().sum(), 0)


if __name__ == '__main__':
    unittest.main()
