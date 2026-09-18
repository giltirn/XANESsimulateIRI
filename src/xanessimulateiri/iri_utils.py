import subprocess
from amscjobmanager.api_general import uploadSmallFile, downloadFile

def tarAndUpload(machine, tarfile_path, totar_dir, dest_dir):
    """Tar the contents of the directory totdar_dir and upload to dest_dir with the provided filename"""    
    print(f"Creating tarball {tarfile_path} from {totar_dir}")
    result = subprocess.run(["tar", "-cvzf", tarfile_path , "-C", totar_dir, "."])
    assert result.returncode == 0

    uploadSmallFile(machine, dest_dir + '/', tarfile_path)

def downloadAndUntar(machine, dest_dir, tarfile_remotepath):
    fn = downloadFile(machine, dest_dir + '/', tarfile_remotepath)
    print(f"Unpacking tarball {fn}")
    result = subprocess.run(["tar", "-xvzf", fn , "-C", dest_dir])
    assert result.returncode == 0