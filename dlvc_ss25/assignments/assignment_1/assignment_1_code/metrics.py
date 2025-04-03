from abc import ABCMeta, abstractmethod
import torch


class PerformanceMeasure(metaclass=ABCMeta):
    """
    A performance measure.
    """

    @abstractmethod
    def reset(self):
        """
        Resets internal state.
        """

        pass

    @abstractmethod
    def update(self, prediction: torch.Tensor, target: torch.Tensor):
        """
        Update the measure by comparing predicted data with ground-truth target data.
        Raises ValueError if the data shape or values are unsupported.
        """

        pass

    @abstractmethod
    def __str__(self) -> str:
        """
        Return a string representation of the performance.
        """

        pass


class Accuracy(PerformanceMeasure):
    """
    Average classification accuracy.
    """

    def __init__(self, classes) -> None:
        self.classes = classes

        self.reset()

    def reset(self) -> None:
        """
        Resets the internal state.
        Initializes internal variables to track overall and per-class accuracy.
        """
        # number of correct predictions per class
        self.correct_pred = {classname: 0 for classname in self.classes}

        # total number of predictions per class
        self.total_pred = {classname: 0 for classname in self.classes}

        # number of correct predictions
        self.n_matching = 0

        # total number of predictions
        self.n_total = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """
        Update the measure by comparing predicted data with ground-truth target data.
        prediction must have shape (batchsize,n_classes) with each row being a class-score vector.
        target must have shape (batchsize,) and values between 0 and c-1 (true class labels).
        Raises ValueError if the data shape or values are unsupported.
        [len(prediction.shape) should be equal to 2, and len(target.shape) should be equal to 1.]
        """

        # ensure valid prediction and target dimensions
        if len(prediction.shape) != 2:
            raise ValueError("Invalid number of `prediction` dimensions.")

        if len(target.shape) != 1:
            raise ValueError("Invalid number of `target` dimensions.")

        # ensure valid prediction shape
        batch_size, n_classes = prediction.shape
        if n_classes != len(self.classes):
            raise ValueError("`prediction` has invalid number of classes.")

        if target.shape[0] != batch_size:
            raise ValueError(
                "Batchsize between `prediction` and `target` do not match."
            )

        # obtain prediction class label - for each row find the column index
        # with the largest entry; shape: [batch_size]
        pred_class_label = torch.argmax(prediction, dim=1)

        # update correct and total number of predictions
        self.n_total += batch_size
        match_mask = pred_class_label == target
        self.n_matching += torch.count_nonzero(match_mask).item()

        # count occurences for each class
        total_counts = torch.bincount(target, minlength=n_classes)
        correct_counts = torch.bincount(target[match_mask], minlength=n_classes)

        # update correct and total number of prections per class
        for class_idx, classname in enumerate(self.classes):
            self.total_pred[classname] += total_counts[class_idx].item()
            self.correct_pred[classname] += correct_counts[class_idx].item()

    def __str__(self):
        """
        Return a string representation of the performance, accuracy and per class accuracy.
        """
        # add accuracy and per class accuracy as lines of string
        lines = []
        lines.append(f"accuracy: {self.accuracy():.4f}")
        lines.append(f"per class accuracy: {self.per_class_accuracy():.4f}")

        # add a line stating the accuracy for each class
        for cls in self.classes:
            if self.total_pred[cls] > 0:
                cls_acc = self.correct_pred[cls] / self.total_pred[cls]
            else:
                cls_acc = 0.0
            lines.append(f"Accuracy for class: {cls:5s} is {cls_acc:.2f}")

        # join all lines into a one string
        return "\n".join(lines)

    def accuracy(self) -> float:
        """
        Compute and return the accuracy as a float between 0 and 1.
        Returns 0 if no data is available (after resets).
        """
        # return 0 if no data is available
        if self.n_total <= 0:
            return 0

        # overall accuracy is number of correct predictions per total number of
        # predictions
        return self.n_matching / self.n_total

    def per_class_accuracy(self) -> float:
        """
        Compute and return the per class accuracy as a float between 0 and 1.
        Returns 0 if no data is available (after resets).
        """
        n_classes = len(self.classes)

        # compute class accuracies
        class_accuracies = [
            (
                self.correct_pred[classname] / self.total_pred[classname]
                if self.total_pred[classname] > 0
                else 0
            )
            for classname in self.classes
        ]

        # compute the mean per class accuracy
        return sum(class_accuracies) / n_classes
