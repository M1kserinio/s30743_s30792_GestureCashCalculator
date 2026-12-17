from app.app import App
import os
import warnings

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")
if __name__ == "__main__":
    App().run()
