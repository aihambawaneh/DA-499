import tensorflow as tf
import cv2
import numpy as np
import os

# Defining required global constants:
NUMBER_OF_CLASSES = 46
INPUT_SIZE = (35, 35)

# Load the image and CNN model:
image_path = f"{os.path.dirname(os.path.abspath(__file__))}/test2.png"
test_image = cv2.imread(image_path)

model_path = f"{os.path.dirname(os.path.dirname(os.path.abspath(__file__)))}/Trained models/traffic35_1.keras"
CNN_model = tf.keras.models.load_model(model_path)


class SignDetection:
    def __init__(self, image):
        self.__image = image

    def roi_generator(self):
        """Generate region proposals using selective search algorithm from OpenCV"""
        # Create the selective search object:
        selective_search = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
        # Load the image into the algorithm:
        selective_search.setBaseImage(self.__image)
        # Switching to the (Quality) algorithm:
        selective_search.switchToSelectiveSearchQuality()
        # Running the algorithm to output a list of rectangles representing all ROI:
        rectangles = selective_search.process()
        return rectangles

    def roi_preparation(self, roi):
        """Prepare a given ROI to feed into the classifier"""
        new_roi = cv2.resize(roi, INPUT_SIZE)
        new_roi = new_roi / 255
        new_roi = np.expand_dims(new_roi, axis=0)
        return new_roi

    def detect(self, rectangles_array, confidence_threshold=0.8):
        """Detects objects in each ROI and feed it to the CNN to classify and calculate the confidence"""
        detections = []
        for x, y, w, h in rectangles_array:
            roi = self.__image[y : y + h, x : x + w]
            if roi.size == 0:
                continue
            prepared_roi = self.roi_preparation(roi)
            prediction_results = CNN_model.predict(prepared_roi, verbose=0)
            class_id = np.argmax(prediction_results)
            confidence = np.max(prediction_results)
            if confidence > confidence_threshold:
                detections.append((x, y, x + w, y + h, class_id, confidence))
        return detections

    def non_maximum_suppression(self, detections_list, overlap_threshold=0.3):
        """Removes overlapping duplicate boxes that refer to the same traffic sign"""
        if len(detections_list) == 0:
            return []
        detections_array = np.array(detections_list)
        pick = []
        x1, y1, x2, y2 = (
            detections_array[:, 0],
            detections_array[:, 1],
            detections_array[:, 2],
            detections_array[:, 3],
        )
        confidence_scores = detections_array[:, 5]
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        sorted_scores_indices = np.argsort(confidence_scores)
        while len(sorted_scores_indices) > 0:
            greatest_confidece_index = sorted_scores_indices[-1]
            pick.append(greatest_confidece_index)
            xx1 = np.maximum(
                x1[greatest_confidece_index], x1[sorted_scores_indices[:-1]]
            )
            yy1 = np.maximum(
                y1[greatest_confidece_index], y1[sorted_scores_indices[:-1]]
            )
            xx2 = np.minimum(
                x2[greatest_confidece_index], x2[sorted_scores_indices[:-1]]
            )
            yy2 = np.minimum(
                y2[greatest_confidece_index], y2[sorted_scores_indices[:-1]]
            )
            w = np.maximum(0, xx2 - xx1 + 1)
            h = np.maximum(0, yy2 - yy1 + 1)
            overlap = (w * h) / area[sorted_scores_indices[:-1]]
            sorted_scores_indices = np.delete(
                sorted_scores_indices,
                np.concatenate(
                    (
                        [len(sorted_scores_indices) - 1],
                        np.where(overlap > overlap_threshold)[0],
                    )
                ),
            )
        return detections_array[pick].astype("int")

    def show(self, final_boxes):
        for x1, y1, x2, y2, cls, conf in final_boxes:
            label = f"Class {cls} ({conf:.2f})"
            cv2.rectangle(self.__image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                self.__image,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
        cv2.imwrite("result.png", self.__image)
        cv2.imshow("Detections", self.__image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def A():
    print("=" * 121)


A()

test = SignDetection(test_image)
rectangles_array = test.roi_generator()
detections = test.detect(rectangles_array)
final_boxes = test.non_maximum_suppression(detections, 0.2)
test.show(final_boxes)
