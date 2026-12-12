"""User-approved M3 stopping override; original numerical sources stay intact."""
from types import SimpleNamespace

NAME = 'M3_CAP50_NO_EARLY_STOP_V1'


def policy():
    return dict(name=NAME,model='model3',max_total_epochs=50,original_patience=15,
                effective_patience=51,early_stopping_enabled=False,counter_reset=False,
                reason='User explicitly requested completing50 total epochs after observed early stop32')


def completed(epoch,bad_epochs,*,force_cap50=False):
    if type(epoch) is not int or not 0<=epoch<=50 or type(bad_epochs) is not int or bad_epochs<0:
        raise ValueError('Invalid saved epoch/bad-epoch counter')
    return epoch>=50 or (not force_cap50 and bad_epochs>=15)


def install(trainer,*,variant='model3'):
    if variant!='model3':raise ValueError('Stop override is authorized only for M3')
    original=trainer.yaml.safe_load
    def load(text):
        config=original(text)
        if config['training']['max_epochs']!=150 or config['training']['early_stopping_patience']!=15:
            raise ValueError('Original stopping/scheduler policy differs; refuse implicit override')
        # At most50 completed epochs exist.51 cannot fire before cap50, while
        # the saved bad_epochs counter remains intact and visible in checkpoints.
        config['training']['early_stopping_patience']=51
        return config
    # Replace only this trainer's loader reference, never global yaml or the
    # base.yaml file whose hash binds the existing model/optimizer checkpoints.
    trainer.yaml=SimpleNamespace(safe_load=load,stop_policy_name=NAME)
