from pathlib import Path
import os,sys,shutil,subprocess
j=Path(__file__).parent
os.chdir(j)
os.environ.update(PYTHONPATH=os.pathsep.join([str(Path(os.environ['PKG'])/'training/2004人口加权'),str(j)]),MPLCONFIGDIR=str(j/'mpl'),OPENBLAS_NUM_THREADS='1')
p=j/'未来预测复现'
sim=p/'4.2 蒙特卡洛模拟'
ins=p/'4.3 寿险与年金定价'
swap=p/'4.4 长寿互换定价'
eq=j/'再保险风险_Wang报价'
for f in [sim,ins,j/'重训/预测']:shutil.copy(j/'predictions.csv',f)
for script in [swap/'lc.py',sim/'simulate.py',ins/'products.py',swap/'swaps.py',eq/'loading.py',j/'figure1.py',j/'figure2.py',j/'stress.py']:
 print(script,flush=True)
 subprocess.run([sys.executable,'-B',str(script)],check=True)
shutil.copy(j/'Fig5_1_equal_sexes.png',j/'paper/Fig5_1.png')

