import unittest
import numpy as np
import pandas as pd

from rules2model import Rules2ClassificationModel, NamedParameters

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

        r = Rules2ClassificationModel(num_x=10, num_c=5, sigma=25)
        p = r.new_param

        r.add_rule(r.x1 > p(0.15), (r.c0, r.c1), "voltage should be high enough")
        r.add_rule(r.x1 > p(0.5), (r.c2,), "voltage must be even higher for C2")
        r.add_rule(r.x2 < p(200), (r.c3, r.c4), "temperature cannot be too high")

        r.add_rule(r.x3 > p(1), (r.c3, r.c1), "dummy rule")

        r1 = r.new_rule(r.x5 < p(.1), (r.c3,), "x5 very small")
        r2 = r.new_rule(r.x5 > p(.9), (r.c3,), "x5 quite big")
        # combine the two rules to a new rule which is triggered if at least one of the part-rules is triggered
        # r1 and r2 itself should not be considered in the final model.
        r.or_combine_rules(r1, r2)

        r.create_symbolic_model()

        self.assertEqual(r._symbolic_model_output.shape, (5, 1))

    def test_020_bbox_classes(self):

        data = np.loadtxt("tests/testdata/bbox_classes.txt")

        xx = data[:, :-1]
        yy = data[:, -1]
        n_params = NamedParameters(
            [
                "no_chars_rel",  # x1
                "bb_width_rel",  # x2
                "bb_height_rel",  # x3
                "bb_center_x_rel",  # x4
                "bb_center_y_rel",  # x5
                "bb_start_x_rel",  # x6
                "bb_start_y_rel",  # x7
                "bb_center_y_total_rel",  # x8
                "no_chars_in_group1_rel",  # x9
                "no_chars_in_group2_rel",  # x10
                "no_chars_in_group3_rel",  # x11
                "no_chars_in_group4_rel",  # x12
                "first_page",  # x13
                "last_page",  # x14
                "has_eqn_tag1",  # x15
                "has_eqn_tag2",  # x16
                "has_eqn_tag3",  # x17
            ]
        )

        # create pd.DataFrame
        df = pd.DataFrame(xx, columns=n_params.para_names)
        df["y"] = yy

        # delete those rows where y is a class which occurs less then 5 times:
        # 1. get the values which occur more then 5 times
        frequent_values = df["y"].value_counts()[df["y"].value_counts() >= 5]
        # 2. select those rows where y in a value in frequent_values
        df2 = df[df["y"].isin(frequent_values.index)]


        r = Rules2ClassificationModel(num_x=n_params.N, num_c=19, sigma=25)

        IPS()
