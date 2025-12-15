import json
import os
from collections import defaultdict

# Load catalog with UTF-8 encoding
with open('catalog.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"Total books in catalog: {len(data['books']):,}")


def get_book_year(book):
    if 'year first' in book:
        return book['year first']
    elif 'year approx' in book:
        return book['year approx']
    elif 'year edition' in book:
        return book['year edition']
    return None


# Find a book actually in 1800-2000 for testing
test_book_id = None
for book_id, book in data['books'].items():
    year = get_book_year(book)
    if year and 1800 <= year <= 2000:
        test_book_id = book_id
        test_year = year
        break

print(f"\nTest book: {test_book_id}, year: {test_year}")

# Check the actual directory structure
base_path = 'text-clean/text-clean'  # Fixed: nested directory
first_digit = str(test_book_id)[0]
test_path = os.path.join(base_path, first_digit, f"{test_book_id}.txt")
print(f"Looking for: {test_path}")
print(f"Exists? {os.path.exists(test_path)}")


# Now bin books by decade with correct path
def get_book_path(book_id, base_path='text-clean/text-clean'):
    book_id_str = str(book_id)
    first_digit = book_id_str[0]
    return os.path.join(base_path, first_digit, f"{book_id_str}.txt")


books_by_decade = defaultdict(list)

for book_id, book in data['books'].items():
    year = get_book_year(book)

    if year and 1800 <= year <= 2000:
        file_path = get_book_path(book_id)
        if os.path.exists(file_path):
            decade = (year // 10) * 10
            books_by_decade[decade].append({
                'id': book_id,
                'path': file_path,
                'title': book.get('title', ''),
                'year': year
            })

# Print summary
print("\nBooks with text files per decade (1800-2000):")
print("=" * 50)
total = 0
for decade in sorted(books_by_decade.keys()):
    count = len(books_by_decade[decade])
    total += count
    print(f"{decade}s: {count:,} books")

print("=" * 50)
print(f"Total: {total:,} books")