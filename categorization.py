"""Extend these sets to categorize custom model classes."""
HUMANS = {'person'}
ANIMALS = {'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'}
ANIMALS.update({'tiger', 'lion', 'leopard', 'snow leopard', 'jaguar', 'cheetah',
                'cougar', 'lynx', 'buffalo', 'camel'})
OBJECTS = set('''bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|stop sign|parking meter|bench|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush'''.split('|'))


def categorize(label, animal_names=()):
    name = label.strip().lower()
    if name in HUMANS:
        return 'Human'
    if name in ANIMALS or name in animal_names:
        return 'Animal'
    if name in OBJECTS:
        return 'Non-living'
    return 'Unknown'
