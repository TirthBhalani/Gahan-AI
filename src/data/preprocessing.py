def parse_xml_annotations(xml_file):
    # Function to parse XML annotations and extract relevant data
    import xml.etree.ElementTree as ET

    tree = ET.parse(xml_file)
    root = tree.getroot()

    annotations = []
    for obj in root.findall('object'):
        label = obj.find('name').text
        bbox = obj.find('bndbox')
        xmin = int(bbox.find('xmin').text)
        ymin = int(bbox.find('ymin').text)
        xmax = int(bbox.find('xmax').text)
        ymax = int(bbox.find('ymax').text)
        cutting = int(obj.find('Cutting').text)

        annotations.append({
            'label': label,
            'bbox': (xmin, ymin, xmax, ymax),
            'cutting': cutting
        })

    return annotations


def prepare_data(image_dir, xml_dir):
    # Function to prepare data for training
    import os
    import cv2

    data = []
    for xml_file in os.listdir(xml_dir):
        if xml_file.endswith('.xml'):
            image_file = xml_file.replace('.xml', '.jpg')
            image_path = os.path.join(image_dir, image_file)
            xml_path = os.path.join(xml_dir, xml_file)

            if os.path.exists(image_path):
                annotations = parse_xml_annotations(xml_path)
                data.append({
                    'image': cv2.imread(image_path),
                    'annotations': annotations
                })

    return data