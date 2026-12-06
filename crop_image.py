import cv2
import os
import argparse
import glob


def main():
    parser = argparse.ArgumentParser(description="Crop ROI from images interactively.")
    parser.add_argument("image_folder", help="Folder containing images.")
    parser.add_argument("--height", type=int, default=240, help="ROI height (default: 240)")
    parser.add_argument("--width", type=int, default=427, help="ROI width (default: 427)")
    args = parser.parse_args()

    image_folder = args.image_folder
    roi_h = args.height
    roi_w = args.width
    cropped_dir = os.path.join(image_folder, "cropped")
    os.makedirs(cropped_dir, exist_ok=True)

    img_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        img_paths.extend(glob.glob(os.path.join(image_folder, ext)))
    img_paths = sorted(img_paths)
    if not img_paths:
        print("No images found in the folder.")
        return

    for img_path in img_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to load {img_path}")
            continue
        h, w = img.shape[:2]
        # Start ROI at center
        x = max(0, w // 2 - roi_w // 2)
        y = max(0, h // 2 - roi_h // 2)

        def redraw():
            display = img.copy()
            cv2.rectangle(display, (x, y), (x + roi_w, y + roi_h), (0, 255, 0), 2)
            cv2.imshow("Image", display)

        # Mouse callback to move ROI center
        def mouse_callback(event, mx, my, flags, param):
            nonlocal x, y
            if event == cv2.EVENT_LBUTTONDOWN:
                # Move ROI so (mx, my) is at the center
                new_x = int(mx - roi_w // 2)
                new_y = int(my - roi_h // 2)
                x = min(max(0, new_x), w - roi_w)
                y = min(max(0, new_y), h - roi_h)
                redraw()

        cv2.namedWindow("Image")
        cv2.setMouseCallback("Image", mouse_callback)
        redraw()

        while True:
            key = cv2.waitKey(0) & 0xFF
            if key == ord('s'):
                roi = img[y:y+roi_h, x:x+roi_w]
                base = os.path.basename(img_path)
                out_path = os.path.join(cropped_dir, base)
                cv2.imwrite(out_path, roi)
                print(f"Saved ROI to {out_path}")
            elif key == ord('n'):
                break
            elif key == 27:  # ESC
                cv2.destroyAllWindows()
                return
            elif key == 81:  # left
                x = max(0, x - 10)
                redraw()
            elif key == 82:  # up
                y = max(0, y - 10)
                redraw()
            elif key == 83:  # right
                x = min(w - roi_w, x + 10)
                redraw()
            elif key == 84:  # down
                y = min(h - roi_h, y + 10)
                redraw()

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
