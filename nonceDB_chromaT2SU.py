import chromadb
import copy
import tqdm

def deep_copy_collection(client, source_name: str, dest_name: str, batch_size: int = 1000):
    """Deep copies a ChromaDB collection to a new collection."""
    source = client.get_collection(source_name)
    
    # Fetch all documents from the source collection
    results = source.get(include=["documents", "metadatas", "embeddings"])
    
    # Delete destination collection if it already exists
    existing = [c.name for c in client.list_collections()]
    if dest_name in existing:
        client.delete_collection(dest_name)
    
    # Create destination collection with same metadata/config
    dest = client.create_collection(
        name=dest_name,
        metadata=copy.deepcopy(source.metadata),
    )
    
    ids = results["ids"]
    total = len(ids)
    for start in tqdm.tqdm(range(0, total, batch_size)):
        end = min(start + batch_size, total)
        dest.add(
            ids=ids[start:end],
            documents=results["documents"][start:end],
            metadatas=results["metadatas"][start:end],
            embeddings=results["embeddings"][start:end],
        )
        #print(f"  Inserted {end}/{total} documents...")
    
    
    print(f"Deep copied '{source_name}' → '{dest_name}'")
    return dest


def remove_img_documents(collection) -> None:
    """Removes all documents whose ID starts with 'img-'."""
    results = collection.get()
    img_ids = [id_ for id_ in results["ids"] if id_.startswith("img-")]
    
    if img_ids:
        collection.delete(ids=img_ids)
        print(f"Removed {len(img_ids)} document(s) with 'img-' prefix.")
    else:
        print("No documents with 'img-' prefix found.")


def main():
    # --- Configuration ---
    SOURCE_COLLECTION = "large"       # Change to your source collection name
    DEST_COLLECTION   = "t2sularge"  # Change to your desired copy name
    PATH_TO_DB = "dinodb_storage"

    client = chromadb.PersistentClient(path=PATH_TO_DB)

    # 1. Deep copy the collection
    print("copy collection")
    #copied = deep_copy_collection(client, SOURCE_COLLECTION, DEST_COLLECTION)
    copied = client.get_collection(DEST_COLLECTION)
    # 2. Print length before removal
    before_count = copied.count()
    print(f"Documents before removal: {before_count}")

    # 3. Remove all documents whose ID starts with 'img-'
    remove_img_documents(copied)

    # 4. Print length after removal
    after_count = copied.count()
    print(f"Documents after removal:  {after_count}")
    print(f"Total removed: {before_count - after_count}")


if __name__ == "__main__":
    main()