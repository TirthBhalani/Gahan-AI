def generate_submission(predictions, output_file):
    import pandas as pd

    # Create a DataFrame from the predictions
    submission_df = pd.DataFrame(predictions, columns=['recording_name', 'frame_number', 'class_name', 'Xmin', 'Ymin', 'Xmax', 'Ymax', 'Cutting'])

    # Save the DataFrame to a CSV file
    submission_df.to_csv(output_file, index=False)

if __name__ == "__main__":
    # Example predictions (this should be replaced with actual model predictions)
    predictions = [
        ['session1', 1, 'EgoVehicle', 100, 150, 200, 250, 1],
        ['session1', 1, 'MotorBike', 120, 160, 220, 260, 0],
        # Add more predictions as needed
    ]

    output_file = '../data/submission.csv'
    generate_submission(predictions, output_file)