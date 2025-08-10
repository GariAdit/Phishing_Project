import os
print("Files in current directory:")
print(os.listdir('.'))

# Check if there are any CSV files
csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
if csv_files:
    print(f"\nCSV files found: {csv_files}")
else:
    print("\nNo CSV files found in current directory")