import cv2
import numpy

# Variables to fine tune according to data
blur_const = 3
detail_const = 0.005
image = "pictures/kaiser.png"


# Blurs and greyscales an image
gray = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
blur = cv2.GaussianBlur(gray, (blur_const, blur_const), 0)

# Finds the edges of the picture
# Fine tune these lower and upper thresholds to meet yo needs for contours (lower both together for more lines, do the opp for less lines)
edges = cv2.Canny(blur, 100, 200)

# Connects the pixels to form lines
contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

# Cleans up small lines
clean_contours = []
for c in contours:
    length = cv2.arcLength(c, closed=False)  
    if length > 20:
        clean = cv2.approxPolyDP(c, detail_const*length, closed=False)                          
        clean_contours.append(clean)

# Creates a blank canvas
canvas = numpy.zeros((edges.shape[0], edges.shape[1], 3), dtype=numpy.uint8)

cv2.drawContours(canvas, clean_contours, -1, (255, 255, 255), 1)

cv2.imshow("Picture", canvas)

cv2.waitKey(0)
cv2.destroyAllWindows()