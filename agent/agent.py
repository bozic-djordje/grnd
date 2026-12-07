def intersective_agent(dataset:list[tuple]) -> dict:
    # Initialise empty semantic map for each word
    semantic_map = {}
    for example in dataset:
        for word in example[1]:
            semantic_map[word] = None

    for word in semantic_map.keys():
        meaning: set = None
        for example in dataset:
            properties = example[0]
            words = example[1]
            if word in words:
                meaning = meaning.intersection(properties) if meaning is not None else properties
        meaning = list(meaning)
        assert(len(meaning) == 1)
        semantic_map[word] = meaning[0]
    return semantic_map
