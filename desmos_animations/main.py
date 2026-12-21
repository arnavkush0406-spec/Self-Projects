import cv2
import numpy

# Variables to fine tune according to data
blur_const = 3
detail_const = 0.01
image = "pictures/kaiser.png"


# Blurs and greyscales an image
gray = cv2.imread(image, cv2.IMREAD_GRAYSCALE)

if gray is None:
    raise FileNotFoundError(f"Unable to load {image}")

blur = cv2.GaussianBlur(gray, (blur_const, blur_const), 0)


# Finds the edges of the picture
edges = cv2.Canny(blur, 100, 200)


# Connects the pixels to form lines
contours, _ = cv2.findContours(
    edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
)


# Cleans up small lines
clean_contours = []

for c in contours:
    length = cv2.arcLength(c, closed=True)

    if length > 20:
        clean = cv2.approxPolyDP(
            c, detail_const * length, closed=True
        )
        clean = clean.reshape(-1, 2)

        if len(clean) >= 2:
            clean_contours.append(clean)


# Generates equations for contoured image
equations = []

for i in range(len(clean_contours)):

    for j in range(len(clean_contours[i])):

        # use the cubic bezeir curve
        # x(t) = (-x0 + 3*x1 - 3*x2 + x3)*t^3 + 3*(x0 - 2*x1 + x2)*t^2 + 3*(x1 - x0)*t + x0
        # y(t) = (-y0 + 3*y1 - 3*y2 + y3)*t^3 + 3*(y0 - 2*y1 + y2)*t^2 + 3*(y1 - y0)*t + y0
        # no need to mention {0<=t<=1 } in print cuz it will be in default when pasted to desmos

        n = len(clean_contours[i])

        x0, y0 = clean_contours[i][(j-1) % n][0], clean_contours[i][(j-1) % n][1]
        x1, y1 = clean_contours[i][j][0], clean_contours[i][j][1]
        x2, y2 = clean_contours[i][(j+1) % n][0], clean_contours[i][(j+1) % n][1]
        x3, y3 = clean_contours[i][(j+2) % n][0], clean_contours[i][(j+2) % n][1]

        height = edges.shape[0]

        y0 = height - 1 - y0
        y1 = height - 1 - y1
        y2 = height - 1 - y2
        y3 = height - 1 - y3

        ctrl_1x = x1 + (x2 - x0)/6
        ctrl_1y = y1 + (y2 - y0)/6

        ctrl_2x = x2 - (x3 - x1)/6
        ctrl_2y = y2 - (y3 - y1)/6 

        x_coordinate = f"{round((-x1 + 3*ctrl_1x - 3*ctrl_2x + x2), 6)}*t^3 + {round(3*(x1 - 2*ctrl_1x + ctrl_2x), 6)}*t^2 + {round(3*(ctrl_1x - x1), 6)}*t + {x1}"
        y_coordinate = f"{round((-y1 + 3*ctrl_1y - 3*ctrl_2y + y2), 6)}*t^3 + {round(3*(y1 - 2*ctrl_1y + ctrl_2y), 6)}*t^2 + {round(3*(ctrl_1y - y1), 6)}*t + {y1}"

        equations.append(f"({x_coordinate}, {y_coordinate})")

# Exports equations
with open("equations.txt", "w") as file:
    file.write("\n".join(equations))


# Diagnostics
height, width = edges.shape

print("Image:", image)
print("Width:", width)
print("Height:", height)
print("Original contours:", len(contours))
print("Clean contours:", len(clean_contours))
print("Total equations:", len(equations))

if equations:
    print("First equation:", equations[0])
    print("Last equation:", equations[-1])

print("\nRecommended Desmos bounds:")
print("X minimum:", -10)
print("X maximum:", width + 10)
print("Y minimum:", -10)
print("Y maximum:", height + 10)


# Creates a blank canvas
canvas = numpy.zeros(
    (height, width, 3), dtype=numpy.uint8
)

cv2.drawContours(canvas, clean_contours, -1, (255, 255, 255), 1)

cv2.imshow("Picture", canvas)

cv2.waitKey(0)
cv2.destroyAllWindows()