import unittest
import numpy as np
import pandas as pd
import os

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

        r.add_rule(r.x1 > p(0.15), (r.c1, r.c2), "voltage should be high enough")
        r.add_rule(r.x1 > p(0.5), (r.c3,), "voltage must be even higher for C2")
        r.add_rule(r.x2 < p(200), (r.c4, r.c5), "temperature cannot be too high")

        r.add_rule(r.x3 > p(1), (r.c4, r.c2), "dummy rule")

        r1 = r.new_condition(r.x5 < p(.1), "x5 very small")
        r2 = r.new_condition(r.x5 > p(.9), "x5 quite big")
        # combine the two rules to a new rule which is triggered if at least one of the part-rules is triggered
        # r1 and r2 itself should not be considered in the final model.
        r.or_combine_conditions(r1, r2, affected_classes=r.c4, description="x5 either small or big")

        r.create_symbolic_model()

        self.assertEqual(r._symbolic_model_output.shape, (5, 1))

    def test_020_bbox_classes(self):

        data = np.loadtxt("tests/testdata/bbox_classes.txt")

        xx = data[:, :-1]
        yy = data[:, -1]
        prm = NamedParameters(
            [
                "no_chars_rel",  # x1
                "bb_width_rel",  # x2
                "bb_height_rel",  # x3
                "bb_center_x_rel",  # x4
                "bb_center_y_rel",  # x5
                "bb_start_x_rel",  # x6
                "bb_start_y_rel",  # x7
                "bb_center_y_total_rel",  # x8
                "fr_chars_in_group1",  # x9
                "fr_chars_in_group2",  # x10
                "fr_chars_in_group3",  # x11
                "fr_chars_in_group4",  # x12
                "first_page",  # x13
                "last_page",  # x14
                "has_eqn_tag1",  # x15
                "has_eqn_tag2",  # x16
                "has_eqn_tag3",  # x17
            ]
        )

        class_labels = {
            1: "(part of) title",  # main heading
            2: "(part of) author information",  # including affiliations
            3: "(part of) abstract text",
            4: "complete ordinary text line",
            5: "partial ordinary text line",
            6: "part of formula (display mode)",
            7: "formula enumeration or tag",
            8: "caption (of figure, table, ...)",
            9: "(part of) page footer (footnote)",
            10: "(part of) page footer (metadata)",
            11: "(part of) metadata (keywords, ...)",
            12: "(part of) intermediate heading",
            13: "complete formula (display mode)",
            14: "(part of) table",
            15: "(part of) listing",
            16: "(part of) figure",
            17: "vertical annotation",
            18: "page number",
            19: "unknown class",
        }

        # create pd.DataFrame
        df = pd.DataFrame(xx, columns=prm.para_names)
        df["y"] = yy

        # delete those rows where y is a class which occurs less then 5 times:
        # 1. get the values which occur more then 5 times
        frequent_values = df["y"].value_counts()[df["y"].value_counts() >= 5]
        # 2. select those rows where y in a value in frequent_values
        df2 = df[df["y"].isin(frequent_values.index)]

        r = Rules2ClassificationModel(num_x=prm.N, num_c=19, sigma=25, class_labels=class_labels)
        p = r.new_param

        c_formula_tag = r.c["formula enumeration or tag"]

        r.add_rule(prm.has_eqn_tag1 > 0.5, c_formula_tag, "matches eqn tag pattern1")
        r.add_rule(prm.has_eqn_tag2 > 0.5, c_formula_tag, "matches eqn tag pattern2")
        r.add_rule(prm.has_eqn_tag3 > 0.5, c_formula_tag, "matches eqn tag pattern3")

        r1 = r.new_condition(prm.bb_center_x_rel < p(0.2), "bbox near left margin")
        r2 = r.new_condition(prm.bb_center_x_rel > p(0.8), "bbox near right margin")

        r.or_combine_conditions(r1, r2, affected_classes=c_formula_tag)

        # # #

        c_ordinary_text_line = r.c["complete ordinary text line"]
        r1 = r.new_condition(prm.no_chars_rel > p(0.8))
        r2 = r.new_condition(prm.no_chars_rel < p(0.9))
        r.and_combine_conditions(r1, r2, affected_classes=c_ordinary_text_line)
        r.add_rule(prm.bb_height_rel > p(0.05), c_ordinary_text_line, "line-height is not too small")

        # # #

        c_abstract_line = r.c["(part of) abstract text"]
        r1 = r.new_condition(prm.no_chars_rel > p(0.85))
        r2 = r.new_condition(prm.no_chars_rel < p(0.95))
        r.and_combine_conditions(r1, r2, affected_classes=c_abstract_line)
        r.add_rule(prm.bb_height_rel < p(0.05), c_abstract_line, "line-height is small")
        r.add_rule(prm.first_page > 0.5, c_abstract_line, "line-height is small")
        r.add_rule(prm.bb_width_rel > p(0.9), c_abstract_line, "line has full width")

        # # #

        r1 = r.new_condition(prm.bb_center_x_rel > p(0.2),)
        r2 = r.new_condition(prm.bb_center_x_rel < p(0.8),)

        c_formula = r.c["part of formula (display mode)"]
        r.and_combine_conditions(r1, r2, affected_classes=c_formula, description="bbox near center")

        r.add_rule(prm.no_chars_rel < p(0.3), c_formula, "only few chars")

        r.add_rule(prm.fr_chars_in_group1 < p(0.5), c_formula, description="not so many ordinary chars")
        r.add_rule(prm.fr_chars_in_group2 > p(0.3), c_formula, description="high fraction of grp2 chars")
        r.add_rule(prm.fr_chars_in_group3 > p(0.3), c_formula, description="high fraction of grp2 chars")
        r.add_rule(prm.fr_chars_in_group4 > p(0.3), c_formula, description="high fraction of grp3 chars")

        # # #

        c_page_number = r.c["page number"]
        r.add_rule(prm.no_chars_rel < p(0.02), c_page_number, description="only few chars")
        r1 = r.new_condition(prm.bb_center_y_rel < p(0.2),)
        r2 = r.new_condition(prm.bb_center_y_rel > p(0.8),)

        r.or_combine_conditions(r1, r2, affected_classes=c_page_number, description="bbox on top/bottom")

        # # #

        # Future Question: how can I achieve the following behavior: if none of the currently defined rule-sets are triggered (enough)
        # then the respective bbox should be classified as class 19 ("unknown class").
        # My preferred strategy would be: first train only with the classes

        r.create_symbolic_model()
        r.create_pytorch_model()

        N_epochs = 25
        model_file = f"tests/testdata/trained_bbox_model_{N_epochs}.pkl"

        # Check if model file exists, if not train and save
        if 1 or not os.path.exists(model_file):
            print("Training model (this may take a while)...")
            # NOTE: this is very slow
            # r.fit_to_data(data)
            r.fit_to_data_pytorch(data, epochs=N_epochs, print_info=True)
            r.save_model(model_file)
            print(f"Model saved to {model_file}")

        # in any case load the saved model (ensure that loading works)
        print(f"Loading existing model from {model_file}")
        r2 = Rules2ClassificationModel.load_model(model_file)
        self.assertEqual(r2.num_c, 5)
        self.assertEqual(r2._symbolic_model_output.shape, (r.num_c, 1))

        X_tensor, y_tensor = r2.select_data_for_relevant_classes(data, pytorch=True)
        filtered_data = np.hstack((X_tensor, y_tensor.reshape(-1, 1)))
        np.savetxt("tests/testdata/filtered_data_c4_6_7.txt", filtered_data)
        outputs = r2.eval_pytorch_model(X_tensor)
        acc = r2.calc_accuracy(X_tensor, y_tensor)
        self.assertGreater(acc, 90)

        # IPS(print_tb=-1)

    def test_030_bbox_mlp_classification(self):
        """
        This MLP-based approach is just a test for comparison.
        """
        import torch
        import torch.nn as nn
        import torch.optim as optim

        data = np.loadtxt("tests/testdata/bbox_classes.txt")

        # Example random data: 15 features per sample, 1000 samples
        X_tensor = torch.FloatTensor(data[:, :-1])
        y_tensor = torch.LongTensor(data[:, -1])

        number_of_inputs = X_tensor.shape[1]

        # Simple dataset and dataloader (batch size = 32)
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

        number_of_classes = len(set(y_tensor))

        # Model definition: 2 hidden layers, ReLU nonlinearity
        class Classifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(number_of_inputs, 64),
                    nn.ReLU(),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, number_of_classes)  # 20 output units, one for each class
                )
            def forward(self, x):
                return self.net(x)

        model = Classifier()
        criterion = nn.CrossEntropyLoss()        # multi-class classification
        optimizer = optim.Adam(model.parameters())

        # Training loop (for a few epochs, e.g., 5)
        for epoch in range(150):
            for inputs, targets in loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    outputs = outputs = model(X_tensor)
                _, predicted = torch.max(outputs, 1)
                acc = (predicted == y_tensor).float().mean().item() * 100
            print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}, Acc: {acc:.4f}")

        model.eval()
        with torch.no_grad():
            outputs = outputs = model(X_tensor)
        _, predicted = torch.max(outputs, 1)
        acc = (predicted == y_tensor).float().mean().item() * 100

        # IPS()
