import json
from mtcnn.mtcnn import MTCNN
import cv2
import os
from multiprocessing import Pool
import sys

splash = (r"""
======================================================
    __  ___                   ______                  
   /  |/  /___ ___________   / ____/________  ____    
  / /|_/ / __ `/ ___/ ___/  / /   / ___/ __ \/ __ \     
 / /  / / /_/ (__  |__  )  / /___/ /  / /_/ / /_/ /
/_/  /_/\__,_/____/____/   \____/_/   \____/ .___/ 
                                          /_/      
=======================================================
        """)


def clear():
    name = os.name
    if name == 'nt':  # windows
        os.system('cls')
    else:
        os.system('clear')


def save_settings(file_path, settings):
    with open(file_path, 'w') as json_file:
        json.dump(settings, json_file, indent=4)
        print("Saved")


def display_settings(settings):
    print("""
========
Settings
========    
    """)
    print("[1] Padding: " + str(settings['padding']))
    print("[2] Input file path: " + settings['path'])
    print("[3] Output file path: " + settings['out'])
    print("[4] Threads: " + str(settings['threads']))
    print("""
========
[5] Menu    
    """)


def settings_menu(file_path, settings):
    while True:
        display_settings(settings)
        choice = input("Select setting (1/2/3/4/5): ")

        if choice == '1':
            new_padding = input("Enter new padding: ")
            try:
                new_padding = int(new_padding)
                settings['padding'] = new_padding
                save_settings(file_path, settings)
            except ValueError:
                print("Invalid input. Please enter a valid integer for padding.")

        elif choice == '2':
            new_path = input("Enter new input path: ")
            settings['path'] = new_path
            save_settings(file_path, settings)

        elif choice == '3':
            new_out = input("Enter new output file path: ")
            settings['out'] = new_out
            save_settings(file_path, settings)

        elif choice == '4':
            new_threads = input("How many concurrent instances: ")
            try:
                new_threads = int(new_threads)
                settings['threads'] = new_threads
                save_settings(file_path, settings)
            except ValueError:
                print("Invalid input. Please enter a valid integer for threads.")

        elif choice == '5':
            break

        else:
            print("Please enter a valid choice, [1-5]")


def init_settings(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as json_file:
            settings = json.load(json_file)

    else:
        settings = {
            'padding': 470,
            'path': '',  # Initialize path as an empty string
            'out': '',
            'threads': 2,  # Initialize threads with a default value (e.g., 2)
        }
        with open(file_path, 'w') as json_file:
            json.dump(settings, json_file, indent=4)

        # If path is empty, prompt the user to set it
        while not settings['path']:
            settings['path'] = input("Enter the input path: ")

        # Save the updated settings with the path
        with open(file_path, 'w') as json_file:
            json.dump(settings, json_file, indent=4)

    return settings


settings = init_settings('settings.json')
path = settings['path']
out = settings['out']
padding = settings['padding']
threads = settings['threads']


def cook_image(image_file):
    print(f"Processing Image: {image_file}")
    image_path = os.path.join(path, image_file)
    image = cv2.imread(image_path)
    if image is not None:
        cooked_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return cooked_image
    else:
        print(f"Failed to load {image_file}")
        return None


# Initialize MTCNN detector inside the worker process
def crop_save(image_filename, cooked_image):
    if cooked_image is None:
        print(f"Skipping {image_filename}: Cooked image is None")
        return None

    # Create detector inside the worker process to avoid TensorFlow multiprocessing issues
    detector = MTCNN()

    # Load original image again for cropping because image_filename is just filename
    image_path = os.path.join(path, image_filename)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load original image for cropping: {image_filename}")
        return None

    faces = detector.detect_faces(cooked_image)
    faces = sorted(faces, key=lambda x: x['confidence'], reverse=True)

    if len(faces) > 0:
        x, y, w, h = faces[0]['box']

        new_w = w + 2 * padding
        new_h = h + 2 * padding

        if new_w / new_h > 45 / 35:
            new_w = int(new_h * 35 / 45)
        else:
            new_h = int(new_w * 45 / 35)

        x -= (new_w - w) // 2
        y -= (new_h - h) // 2

        x = max(0, x)
        y = max(0, y)
        w = min(new_w, image.shape[1] - x)
        h = min(new_h, image.shape[0] - y)

        ROI = image[y:y + h, x:x + w]
        return ROI
    else:
        print(f"No faces found in {image_filename}")
        return None


def process_cropped_images(images, cooked_images):
    num_processes = int(threads)
    with Pool(num_processes) as pool:
        cropped_faces = pool.starmap(crop_save, zip(images, cooked_images))
    return cropped_faces


def process_images(image_files):
    num_processes = int(threads)
    print(f"Processing Images: {image_files} - Process ID: {os.getpid()}")
    with Pool(num_processes) as pool:
        cooked_images = pool.map(cook_image, image_files)

    cropped_faces = process_cropped_images(image_files, cooked_images)

    for image_file, cropped_face in zip(image_files, cropped_faces):
        if cropped_face is not None:
            output_path = os.path.join(out, f"cropped_{image_file}")
            cv2.imwrite(output_path, cropped_face)
            print(f"{image_file} Processed and saved as {output_path}")
        else:
            print(f"{image_file} was not processed successfully / no face detected.")


def process_single_image(image_file):
    if not os.path.exists(image_file):
        print(f"Error: File '{image_file}' does not exist.")
        return

    if not image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
        print(f"Error: '{image_file}' is not a valid image file.")
        return

    cooked_image = cook_image(image_file)
    if cooked_image is not None:
        # Detector must be created here too to avoid issues with multiprocessing fork
        detector = MTCNN()
        faces = detector.detect_faces(cooked_image)
        faces = sorted(faces, key=lambda x: x['confidence'], reverse=True)

        if len(faces) > 0:
            x, y, w, h = faces[0]['box']

            new_w = w + 2 * padding
            new_h = h + 2 * padding

            if new_w / new_h > 45 / 35:
                new_w = int(new_h * 35 / 45)
            else:
                new_h = int(new_w * 45 / 35)

            x -= (new_w - w) // 2
            y -= (new_h - h) // 2

            x = max(0, x)
            y = max(0, y)
            image = cv2.imread(image_file)
            if image is None:
                print(f"Failed to load original image: {image_file}")
                return
            w = min(new_w, image.shape[1] - x)
            h = min(new_h, image.shape[0] - y)

            ROI = image[y:y + h, x:x + w]
            output_path = os.path.join(out, f"cropped_{os.path.basename(image_file)}")
            cv2.imwrite(output_path, ROI)
            print(f"{image_file} Processed and saved as {os.path.basename(output_path)}")
        else:
            print(f"No faces found in {image_file}")
    else:
        print(f"Failed to process {image_file}")


def main_menu():
    try:
        while True:
            #clear()
            print(splash)
            print("[1] Start job in > " + settings['path'])
            print("[2] Settings")
            print("[3] Quit")

            choice = input("Enter your choice (1/2/3): ")

            if choice == '1':
                if len(sys.argv) > 1:
                    image_files = [file for file in sys.argv[1:] if file.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    if image_files:
                        for image_file in image_files:
                            image_path = os.path.join(settings['path'], image_file)
                            cooked_image = cook_image(image_file)
                            cropped_face = crop_save(image_file, cooked_image)

                            if cropped_face is not None:
                                output_path = os.path.join(settings['path'], "cropped_" + image_file)
                                cv2.imwrite(output_path, cropped_face)
                                print(f"{image_file} Processed and saved as cropped_{image_file}")
                            else:
                                print(f"No faces found in {image_file}. Saving original image.")
                                original_image = cv2.imread(image_file)
                                if original_image is not None:
                                    output_path = os.path.join(out, f"original_{os.path.basename(image_file)}")
                                    cv2.imwrite(output_path, original_image)
                                    print(f"Original image saved as {os.path.basename(output_path)}")
                                else:
                                    print(f"Failed to load: {image_file}")
                    else:
                        print("No valid image files specified as command-line arguments.")
                else:
                    image_files = [f for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                    process_images(image_files)
            elif choice == '2':
                clear()
                settings_menu('settings.json', settings)
            elif choice == '3':
                print("Quitting the program.")
                return True
            elif choice.lower() == "menu":
                continue
            else:
                print("Invalid choice. Please select a valid option.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()  # Required for PyInstaller compatibility

    if len(sys.argv) > 1:
        image_file_to_process = sys.argv[1]
        process_single_image(image_file_to_process)
    else:
        while not main_menu():
            pass
