def parse_xml(xml_file):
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


def parse_directory(xml_directory):
    import os

    all_annotations = []
    for xml_file in os.listdir(xml_directory):
        if xml_file.endswith('.xml'):
            annotations = parse_xml(os.path.join(xml_directory, xml_file))
            all_annotations.extend(annotations)

    return all_annotations