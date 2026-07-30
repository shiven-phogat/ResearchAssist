from sqlalchemy import Column, Integer, String, Float, ForeignKey, Table, Text
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

# ==========================================
# JUNCTION TABLES (Edges)
# ==========================================
paper_task_link = Table('paper_task', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id', ondelete="CASCADE"), primary_key=True),
    Column('task_name', String, ForeignKey('tasks.name', ondelete="CASCADE"), primary_key=True)
)

paper_model_link = Table('paper_model', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id', ondelete="CASCADE"), primary_key=True),
    Column('model_name', String, ForeignKey('models.name', ondelete="CASCADE"), primary_key=True)
)

paper_dataset_link = Table('paper_dataset', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id', ondelete="CASCADE"), primary_key=True),
    Column('dataset_name', String, ForeignKey('datasets.name', ondelete="CASCADE"), primary_key=True)
)

# ==========================================
# ENTITY NODES
# ==========================================
class Paper(Base):
    __tablename__ = 'papers'
    id = Column(String, primary_key=True) # e.g., arXiv ID or PWC URL
    title = Column(Text, nullable=False, index=True)
    abstract = Column(Text)
    year = Column(Integer, index=True) # Indexed for time-aware ranking
    
    # Relationships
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
    name = Column(String, nullable=False, index=True)
    value = Column(Float)
    
    # Foreign Keys mapping back to the evaluation setup
    paper_id = Column(String, ForeignKey('papers.id', ondelete="CASCADE"), index=True)
    model_name = Column(String, ForeignKey('models.name', ondelete="CASCADE"), index=True)
    dataset_name = Column(String, ForeignKey('datasets.name', ondelete="CASCADE"), index=True)