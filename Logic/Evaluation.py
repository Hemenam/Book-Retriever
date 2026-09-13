import math
from typing import List


class Evaluation:


    def __init__(self, name: str):
        self.name = name


    def _validate(self, actual: List[List[str]], predicted: List[List[str]]):
        if len(actual) != len(predicted):
            raise ValueError("actual and predicted must have the same length")


    def calculate_precision(
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        self._validate(actual, predicted)
        if not predicted:
            return 0.0
        scores = []
        for a, p in zip(actual, predicted):
            if not p:
                scores.append(0.0)
                continue
            a_set = set(a)
            hits = sum(1 for item in p if item in a_set)
            scores.append(hits / len(p))
        return sum(scores) / len(scores)

    def calculate_recall(
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        self._validate(actual, predicted)
        if not actual:
            return 0.0
        scores = []
        for a, p in zip(actual, predicted):
            if not a:
                scores.append(0.0)
                continue
            a_set = set(a)
            hits = sum(1 for item in p if item in a_set)
            scores.append(hits / len(a))
        return sum(scores) / len(scores)

    def calculate_F1(
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        p = self.calculate_precision(actual, predicted)
        r = self.calculate_recall(actual, predicted)
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    
    def _average_precision_single(
        self, actual: List[str], predicted: List[str]
    ) -> float:

        if not actual:
            return 0.0
        a_set = set(actual)
        hits = 0
        cumulative_precision = 0.0
        for i, item in enumerate(predicted, start=1):
            if item in a_set:
                hits += 1
                cumulative_precision += hits / i
        return cumulative_precision / len(a_set)

    def calculate_AP(
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        self._validate(actual, predicted)
        if not actual:
            return 0.0
        aps = [self._average_precision_single(a, p) for a, p in zip(actual, predicted)]
        return sum(aps) / len(aps)

    def calculate_MAP(
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        return self.calculate_AP(actual, predicted)

  
    def _dcg_single(self, actual: List[str], predicted: List[str]) -> float:
       
        a_set = set(actual)
        dcg = 0.0
        for i, item in enumerate(predicted, start=1):
            rel = 1 if item in a_set else 0
            if rel:
                dcg += rel / math.log2(i + 1)
        return dcg

    def cacluate_DCG(  
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        self._validate(actual, predicted)
        if not actual:
            return 0.0
        return sum(self._dcg_single(a, p) for a, p in zip(actual, predicted)) / len(actual)

    def cacluate_NDCG(  
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
     
        self._validate(actual, predicted)
        if not actual:
            return 0.0

        ndcgs = []
        for a, p in zip(actual, predicted):
            dcg = self._dcg_single(a, p)
            ideal_k = min(len(a), len(p))
            ideal_predicted = list(a)[:ideal_k] if ideal_k > 0 else []
            idcg = self._dcg_single(a, ideal_predicted)
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        return sum(ndcgs) / len(ndcgs)


    def cacluate_RR(  
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        self._validate(actual, predicted)
        if not actual:
            return 0.0
        rrs = []
        for a, p in zip(actual, predicted):
            a_set = set(a)
            rr = 0.0
            for i, item in enumerate(p, start=1):
                if item in a_set:
                    rr = 1.0 / i
                    break
            rrs.append(rr)
        return sum(rrs) / len(rrs)

    def cacluate_MRR(  
        self, actual: List[List[str]], predicted: List[List[str]]
    ) -> float:
        return self.cacluate_RR(actual, predicted)

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    def print_evaluation(self, precision, recall, f1, ap, map, dcg, ndcg, rr, mrr):
        print(f"name = {self.name}")
        print(f"Precision = {precision:.6f}")
        print(f"Recall = {recall:.6f}")
        print(f"F1 = {f1:.6f}")
        print(f"AP = {ap:.6f}")
        print(f"MAP = {map:.6f}")
        print(f"DCG = {dcg:.6f}")
        print(f"NDCG = {ndcg:.6f}")
        print(f"RR = {rr:.6f}")
        print(f"MRR = {mrr:.6f}")

    def log_evaluation(self, precision, recall, f1, ap, map, dcg, ndcg, rr, mrr):
       
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'ap': ap,
                    'map': map,
                    'dcg': dcg,
                    'ndcg': ndcg,
                    'rr': rr,
                    'mrr': mrr,
                })
        except Exception:
            pass

    def calculate_evaluation(
        self, actual: List[List[str]], predicted: List[List[str]]
    ):
      
        precision = self.calculate_precision(actual, predicted)
        recall = self.calculate_recall(actual, predicted)
        f1 = self.calculate_F1(actual, predicted)
        ap = self.calculate_AP(actual, predicted)
        map_ = self.calculate_MAP(actual, predicted)
        dcg = self.cacluate_DCG(actual, predicted)
        ndcg = self.cacluate_NDCG(actual, predicted)
        rr = self.cacluate_RR(actual, predicted)
        mrr = self.cacluate_MRR(actual, predicted)

        self.print_evaluation(precision, recall, f1, ap, map_, dcg, ndcg, rr, mrr)
        self.log_evaluation(precision, recall, f1, ap, map_, dcg, ndcg, rr, mrr)

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'ap': ap,
            'map': map_,
            'dcg': dcg,
            'ndcg': ndcg,
            'rr': rr,
            'mrr': mrr,
        }