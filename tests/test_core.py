import unittest

# for debugging
from ipydex import IPS

# useful for debugging
# from ipydex import IPS, activate_ips_on_exception
# activate_ips_on_exception()
# see also https://github.com/cknoll/ipydex?tab=readme-ov-file#ipydex-usage-in-unittests-using-pytest


class TestCore(unittest.TestCase):
    def setUp(self):
        # put generic setup code here
        pass

    # recommendation: number your tests to achieve predictable ordering
    def test_010_core(self):
        from rules2model import Rules2ClassificationModel  # import main class

        r = Rules2ClassificationModel(num_x=10, num_c=5, sigma=25)
        p = r.new_param

        r.add_rule(r.x1 > p(0.15), (r.c0, r.c1), "voltage should be high enough")
        r.add_rule(r.x1 > p(0.5), (r.c2,), "voltage must be even higher for C2")
        r.add_rule(r.x2 < p(200), (r.c3, r.c4), "temperature cannot be too high")

        r.add_rule(r.x3 > p(1), (r.c3, r.c1), "dummy rule")
        r.create_symbolic_model()

        self.assertEqual(r._symbolic_model_output.shape, (5, 1))
