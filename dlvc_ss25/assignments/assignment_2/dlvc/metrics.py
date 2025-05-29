from abc import ABCMeta, abstractmethod
import torch


class PerformanceMeasure(metaclass=ABCMeta):
    '''
    A performance measure.
    '''

    @abstractmethod
    def reset(self):
        '''
        Resets internal state.
        '''

        pass

    @abstractmethod
    def update(self, prediction: torch.Tensor, target: torch.Tensor):
        '''
        Update the measure by comparing predicted data with ground-truth target data.
        Raises ValueError if the data shape or values are unsupported.
        '''

        pass

    @abstractmethod
    def __str__(self) -> str:
        '''
        Return a string representation of the performance.
        '''

        pass


class SegMetrics(PerformanceMeasure):
    '''
    Mean Intersection over Union.
    '''

    def __init__(self, classes: list):
        self.classes = classes

        self.reset()

    def reset(self) -> None:
        """
        Resets the internal state.
        """

        # get the number of classes
        C = len(self.classes)

        # initialize the confusion matrix of shape [C, C]
        self.confusion_matrix = torch.zeros((C, C), dtype=torch.int64)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """
        Update the measure by comparing predicted data with ground-truth target data.
        prediction must have shape (b,c,h,w) where b=batchsize, c=num_classes, h=height, w=width.
        target must have shape (b,h,w) and values between 0 and c-1 (true class labels).
        Raises ValueError if the data shape or values are unsupported.
        Make sure to not include pixels of value 255 in the calculation since those are to be ignored.
        """
        # ensure prediction shape [b, c, h, w]
        if prediction.ndim != 4:
            raise ValueError(
                f"Unexpected `prediction` shape. Expected: [b, c, h, w], Current: {prediction.shape}"
            )
        b, c, h, w = prediction.shape

        # ensure target shape [b, h, w]
        if target.ndim != 3:
            raise ValueError(
                f"Unexpected `target` shape. Expected: [b, h, w], Current: {target.shape}"
            )

        # ensure prediction and target dimensions match
        if target.shape != (b, h, w):
            raise ValueError(
                f"`target` ([b, h, w]={target.shape}) and `prediction` ([b, h, w]={[b, h, w]}) dimensions do not match."
            )

        # ensure values number of classes match
        C = len(self.classes)
        if c != C:
            raise ValueError(
                f"Number of classes do not match. Number of `prediction` classes, c={c}. Number of true class labels, C={C}."
            )

        # create a mask ignoring pixels of value 255
        valid_pixels = target != 255

        # get the indices of the maximum value of all elements in the
        # predictions considering all classes (dim=1), giving shape [b, h, w]
        preds = prediction.argmax(dim=1)

        # flatten valid predictions and targets, giving shape [N]
        flattened_pred = preds[valid_pixels]
        flattened_target = target[valid_pixels]

        # initialize indices of the confusion matrix where we have (true, pred)
        idx = flattened_target * C + flattened_pred

        # count the frequency of true predictions, where minimum number of bins
        # is CxC (i.e., the full confusion matrix). Essentially we count how
        # many times the pair (true, pred) occured
        true_pred_counts = torch.bincount(idx, minlength=C * C).reshape(C, C)

        # accumulate true prediction counts to the confusion matrix
        self.confusion_matrix += true_pred_counts

    def __str__(self):
        """
        Return a string representation of the performance, mean IoU.
        e.g. "mIou: 0.54"
        """
        return f"mIoU: {self.mIoU()}"

    def mIoU(self) -> float:
        """
        Compute and return the mean IoU as a float between 0 and 1.
        Returns 0 if no data is available (after resets).
        If the denominator for IoU calculation for one of the classes is 0,
        use 0 as IoU for this class.
        """
        # return 0 if no data is available
        if self.confusion_matrix.sum().item() == 0:
            return 0.0

        # true positives are the diagonal entries of the confusion matrix which
        # has a shape of [C], where C is the number of classes
        true_positives = torch.diag(self.confusion_matrix)

        # compute the total ground-truth (i.e., sum over each row)
        gt_sum = self.confusion_matrix.sum(dim=1)

        # compute the total predicted (i.e., sum over each column)
        pred_sum = self.confusion_matrix.sum(dim=0)

        # evaluate the false positives (i.e., prediction was row i but the GT
        # was something else) - we can compute this as:
        #   \sum_{j \neq i} CM[j, i] = \sum_j CM[j, i] - TP_i
        false_positives = pred_sum - true_positives

        # evaluate the false negatives (i.e., GT was row i but we predicted
        # something else) - we can compute this as:
        #   \sum_{j \neq i} CM[i, j] = \sum_j CM[i, j] - TP_i
        false_negatives = gt_sum - true_positives

        # intersection over union is computed as TP / (TP + FP + FN), where
        # TP is true positives, FN is false negatives and FP is false positives
        denom = true_positives + false_negatives + false_positives
        per_class_iou = torch.where(
            denom > 0, true_positives / denom, other=torch.zeros_like(denom)
        )

        # return the mean IoU
        return per_class_iou.mean().item()
