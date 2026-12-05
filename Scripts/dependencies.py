"""Read one environment section from the root dependency catalog."""
import argparse
from pathlib import Path
import re

CATALOG = Path(__file__).resolve().parents[1] / 'requirements.txt'


def package_name(requirement):
    match = re.fullmatch(r'([A-Za-z0-9][A-Za-z0-9_.-]*)([<>=!~].*)?', requirement)
    if not match:
        raise ValueError(f'Expected a package requirement, found: {requirement}')
    return re.sub(r'[-_.]+', '-', match[1]).lower()


def read_sections(path=CATALOG):
    sections = {}
    current = None
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        header = re.fullmatch(r'\[([a-z0-9-]+)\]', line)
        if header:
            current = header[1]
            if current in sections:
                raise ValueError(f'Duplicate section [{current}] at line {number}.')
            sections[current] = {}
        else:
            if current is None:
                raise ValueError(f'Requirement outside a section at line {number}.')
            name = package_name(line)
            if name in sections[current]:
                raise ValueError(f'Duplicate {name} in [{current}].')
            sections[current][name] = line
    return sections


def pinned_versions(profile, names):
    """Read the final runtime pins, including Part 3's explicit overrides."""
    selected = {'part1': ('part1',), 'part2': ('part2',),
                'part3': ('part2', 'part3'), 'artifixer': ('part3-artifixer',)}[profile]
    sections = read_sections()
    requirements = {}
    for section in selected:
        requirements.update(sections[section])
    result = {}
    for name in names:
        requirement = requirements[name]
        match = re.fullmatch(r'[A-Za-z0-9_.-]+==([^,;\s]+)', requirement)
        if not match:
            raise ValueError(f'The runtime check requires an exact pin: {requirement}')
        result[name] = match[1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('section')
    parser.add_argument('--packages', nargs='+', help='Export only these package specifications.')
    args = parser.parse_args()
    try:
        sections = read_sections()
        if args.section not in sections:
            raise ValueError(f'Unknown section {args.section}; choose from {", ".join(sections)}.')
        selected = sections[args.section]
        names = [package_name(n) for n in args.packages] if args.packages else selected
        for name in names:
            if name not in selected:
                raise ValueError(f'Package {name} is absent from [{args.section}].')
        for name in names:
            print(selected[name])
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
