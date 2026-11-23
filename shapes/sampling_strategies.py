from collections import defaultdict
import numpy as np


def latin_square(k_min, k_max):
    n = k_max - k_min + 1
    i = np.arange(n)
    return k_min + (i[:, None] + i[None, :]) % n


def extend_sperner_system(sperner_kps:list[list[set]], k:int) -> list[list[dict]]:
    """ Extending Sperner k-partition system on n-k elements into 
        a system of n elements (Theorem 6.1 (Li & Meagher 2013))
    Args:
        sperner_kps (list[list[set]]): Sperner k-partition system on n-k elements
        k (int): Number of classes in each partition
    Returns:
        list[list[dict]]: Sperner k-partition system on n elements
    """
    if sperner_kps is None or not sperner_kps:
        p = [{i} for i in range(1, k+1)]
        return [p]

    k_min = sum(len(clss) for clss in sperner_kps[0])
    lat_k = latin_square(k_min=k_min+1, k_max=k_min+k)
    return  [[clss | {int(x)} for clss, x in zip(p, row)] for p in sperner_kps for row in lat_k]


def make_sperner_system(m:int, k:int) -> list[list[dict]]:
    """Sperner k-partition system creation (Definition 2.12, Example A.4)    
    Args:
        m (int): Number of k-partitions
        k (int): Number of classes in each partition
    Returns:
        list[list[dict]]: Sperner k-partition system
    """ 
    if k == 1 and m > 1:
        raise ValueError("Sperner k-partition systems undefined for k = 1 and m > 1.")
    
    sperner_kps = []
    while len(sperner_kps) < m:
        sperner_kps: list[list[dict]] = extend_sperner_system(sperner_kps=sperner_kps, k=k)
    return sperner_kps[0:m]


def assign_sperner_codes(sperner_kps:list[list[set]], properties:list[list]) -> dict:
    feature_dict = dict()
    for p_ind in range(len(properties)):
        for ftr_ind in range(len(properties[p_ind])):
            feature_dict[frozenset(sperner_kps[p_ind][ftr_ind])] = properties[p_ind][ftr_ind]
    return feature_dict


def make_sufficient_set(properties:list[list]) -> list[list]:
    """Creates the sufficient dataset from a list of properties 
        and their features (Definition 2.13)
    Args:
        properties (list[list]): List of properties and features of each property
    Returns:
        list[list]: sufficient dataset
    """
    m = len(properties)
    k = len(properties[0])
    sperner_kps = make_sperner_system(m=m, k=k)

    feature_dict = assign_sperner_codes(sperner_kps=sperner_kps, properties=properties)
    
    referents = defaultdict(list)
    for p_ind in range(len(sperner_kps)):
        partition = sperner_kps[p_ind]
        for clss_ind in range(len(partition)):
            clss = partition[clss_ind]
            for x in clss:
                referents[x].append(feature_dict[frozenset(clss)])
    referents_sorted = dict(sorted(referents.items()))
    return [val for val in referents_sorted.values()]

    
if __name__ == '__main__':
    a = make_sperner_system(m=10000, k=3)
    properties = [["small", "medium", "big", "huge"],
                  ["red", "green", "blue", "yellow"],
                  ["square", "triangle", "circle", "diamond"]]
    referents = make_sufficient_set(properties=properties)
    print(referents)