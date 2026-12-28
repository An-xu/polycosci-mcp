import os
import sys

def extract_last_rg_values(pid_file):
    """Read the last complete block of a LAMMPS ``fix ave/time ... vector`` file.

    After the comment lines, each block has a header line "<timestep> <nrows>" and nrows data
    lines "<row-index> <value>". Returns the values of the block, or None if no block is
    complete.
    """
    with open(pid_file, 'r') as file:
        lines = file.readlines()

    blocks = []      # complete blocks of values
    current = None   # values for the block being read (None = at a header)
    expected = 0     # rows expected in the block being read

    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if current is None:
            # Block header: "<timestep> <nrows>"
            if len(parts) < 2:
                print(f"Error: malformed block header line: {line}")
                return None
            try:
                expected = int(parts[1])
            except ValueError:
                print(f"Error: malformed block header line: {line}")
                return None
            current = []
            if expected == 0:
                current = None
            continue
        # Data line: "<row-index> <value>"
        try:
            current.append(float(parts[1]))
        except (ValueError, IndexError) as e:
            print(f"Error parsing Rg values: {e}")
            return None
        if len(current) == expected:
            blocks.append(current)
            current = None

    # Ignore a block that is cut off at the end
    if not blocks:
        print("Error: no complete data block found.")
        return None

    return blocks[-1]


def process_rg_results(pid):
    pid_file = f"{pid}_Rg.data"
    if not os.path.exists(pid_file):
        print(f"Missing: {pid_file}")
        return

    rg_values = extract_last_rg_values(pid_file)
    if not rg_values:
        return

    rg_mean = sum(rg_values) / len(rg_values)

    # Save to new file
    output_file = f"{pid}_Rg_result.dat"
    with open(output_file, 'w') as f:
        f.write(f"{rg_mean:.6f}\n")

    print(f"Rg mean value for {pid} saved to {output_file}")


# Entry point
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python update_rg.py <PID>")
    else:
        process_rg_results(sys.argv[1])
