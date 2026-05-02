try:
    import jose
    print("jose imported successfully")
    from jose import jwt
    print("jwt imported successfully")
    import passlib
    print("passlib imported successfully")
except ImportError as e:
    print(f"Import failed: {e}")
except Exception as e:
    print(f"Error: {e}")
