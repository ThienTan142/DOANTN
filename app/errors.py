class AppError(Exception):
    def __init__(self,status,code,message,details=None):
        self.status,self.code,self.message,self.details=status,code,message,details
        super().__init__(message)

    def body(self):
        error=dict(code=self.code,message=self.message)
        if self.details is not None:error['details']=self.details
        return dict(error=error)
