"""Per-layer logistic regression probes.

Label 0 = faithful text, label 1 = adversarial or irrelevant text. Trains one probe per
layer on the training split, selects the layer and the threshold tau on the validation
split, and reports AUC and F1 per layer, averaged over 3 seeds. Also evaluates the
faithful-vs-adversarial subset without irrelevant items (pending decision P07).
The selected probe outputs p, the conflict probability used by the arbitration.
"""
