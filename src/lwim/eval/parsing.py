"""Map generated text to a label of the task's closed answer set.

The base paper does not describe how answers are matched. Rules to implement: normalise
case and punctuation, accept an exact match or a unique answer mention, and mark
anything else as unparsed (counted as wrong, and reported separately).
"""
