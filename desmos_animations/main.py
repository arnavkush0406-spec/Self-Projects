import cv2

image1 = cv2.imread("pictures/kaiser.png", cv2.IMREAD_COLOR)
image2 = cv2.imread("pictures/kaiser.png", cv2.IMREAD_GRAYSCALE)
image3 = cv2.imread("pictures/kaiser.png", cv2.IMREAD_UNCHANGED)

if image1 is None:
    print("Unable to read image 1")
else:
    print("image 1 loaded")
if image2 is None:
    print("Unable to read image 2")
else:
    print("Image 2 is loaded")
if image3 is None:
    print("Unable to read image 3")
else:
    print("Image 3 is loaded")
