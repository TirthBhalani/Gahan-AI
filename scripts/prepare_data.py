def prepare_data(data_dir, output_dir):
    import os
    import xml.etree.ElementTree as ET
    import pandas as pd
    from sklearn.model_selection import train_test_split

    # Create output directories if they don't exist
    os.makedirs(output_dir, exist_ok=True)

    # Initialize lists to hold data
    records = []

    # Parse XML files and extract relevant information
    for session in os.listdir(data_dir):
        session_path = os.path.join(data_dir, session)
        if os.path.isdir(session_path):
            for xml_file in os.listdir(session_path):
                if xml_file.endswith('.xml'):
                    xml_path = os.path.join(session_path, xml_file)
                    tree = ET.parse(xml_path)
                    root = tree.getroot()

                    for obj in root.findall('object'):
                        name = obj.find('name').text
                        bbox = obj.find('bndbox')
                        xmin = int(bbox.find('xmin').text)
                        ymin = int(bbox.find('ymin').text)
                        xmax = int(bbox.find('xmax').text)
                        ymax = int(bbox.find('ymax').text)
                        cutting = int(obj.find('Cutting').text)

                        records.append({
                            'recording_name': session,
                            'frame_number': xml_file.split('.')[0],
                            'class_name': name,
                            'Xmin': xmin,
                            'Ymin': ymin,
                            'Xmax': xmax,
                            'Ymax': ymax,
                            'Cutting': cutting
                        })

    # Convert records to DataFrame
    df = pd.DataFrame(records)

    # Split the data into training and validation sets
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    # Save the prepared data
    train_df.to_csv(os.path.join(output_dir, 'train_data.csv'), index=False)
    val_df.to_csv(os.path.join(output_dir, 'val_data.csv'), index=False)

if __name__ == "__main__":
    prepare_data('data/Train', 'data/Prepared')