"""
启动脚本 - 玩家洞察分析系统
运行此脚本启动Streamlit应用
"""

import subprocess
import sys
import os

def main():
    """启动Streamlit应用"""
    app_file = "player_insight_app.py"
    
    if not os.path.exists(app_file):
        print(f"❌ 错误：未找到应用文件 {app_file}")
        sys.exit(1)
    
    print("🚀 正在启动玩家洞察分析系统...")
    print("📝 应用将在浏览器中自动打开")
    print("💡 如果浏览器未自动打开，请访问: http://localhost:8501")
    print("\n按 Ctrl+C 停止应用\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", app_file,
            "--server.port", "8501",
            "--server.headless", "false"
        ])
    except KeyboardInterrupt:
        print("\n\n👋 应用已停止")
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("\n💡 请确保已安装Streamlit: pip install streamlit")

if __name__ == "__main__":
    main()
