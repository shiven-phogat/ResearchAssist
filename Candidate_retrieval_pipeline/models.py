from sqlalchemy import Column, Integer, String, Float, ForeignKey, Table
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

# Junction Tables for Edges
paper_task_link = Table('paper_task', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id'), primary_key=True),
    Column('task_name', String, ForeignKey('tasks.name'), primary_key=True)
)

paper_model_link = Table('paper_model', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id'), primary_key=True),
    Column('model_name', String, ForeignKey('models.name'), primary_key=True)
)

paper_dataset_link = Table('paper_dataset', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id'), primary_key=True),
    Column('dataset_name', String, ForeignKey('datasets.name'), primary_key=True)
)

class Paper(Base):
    __tablename__ = 'papers'
    id = Column(String, primary_key=True) 
    title = Column(String, nullable=False)
    abstract = Column(String)
    year = Column(Integer) 
    
    tasks = relationship('Task', secondary=paper_task_link, backref='papers')
    models = relationship('Model', secondary=paper_model_link, backref='papers')
    datasets = relationship('Dataset', secondary=paper_dataset_link, backref='papers')

class Task(Base):
    __tablename__ = 'tasks'
    name = Column(String, primary_key=True)

class Model(Base):
    __tablename__ = 'models'
    name = Column(String, primary_key=True)

class Dataset(Base):
    __tablename__ = 'datasets'
    name = Column(String, primary_key=True)

class Metric(Base):
    __tablename__ = 'metrics'
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False)
    value = Column(Float)
    paper_id = Column(String, ForeignKey('papers.id'))
    model_name = Column(String, ForeignKey('models.name'))
    dataset_name = Column(String, ForeignKey('datasets.name'))