"""
Dynamic covariate schema management for PASSEXP backend.

This module handles loading and validating covariate schemas from JSON configuration.
"""

import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
from pydantic import BaseModel, Field, ValidationError, create_model
from pydantic.fields import FieldInfo

logger = logging.getLogger(__name__)


class CovariateField:
    """Represents a single covariate field configuration."""
    
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.type = config.get('type', 'string')
        self.required = config.get('required', False)
        self.description = config.get('description', '')
        self.validation = config.get('validation', {})
        self.preprocessing = config.get('preprocessing', {})
    
    def get_python_type(self):
        """Convert schema type to Python type."""
        type_mapping = {
            'numeric': float,
            'integer': int,
            'string': str,
            'boolean': bool,
            'categorical': str
        }
        
        base_type = type_mapping.get(self.type, str)
        
        # Make optional if not required
        if not self.required:
            return Optional[base_type]
        
        return base_type
    
    def get_pydantic_field(self) -> FieldInfo:
        """Generate Pydantic field configuration."""
        field_kwargs = {
            'description': self.description,
        }
        
        # Add validation constraints
        if self.type == 'numeric' and self.validation:
            if 'min' in self.validation:
                field_kwargs['ge'] = self.validation['min']
            if 'max' in self.validation:
                field_kwargs['le'] = self.validation['max']
        
        elif self.type == 'integer' and self.validation:
            if 'min' in self.validation:
                field_kwargs['ge'] = self.validation['min']
            if 'max' in self.validation:
                field_kwargs['le'] = self.validation['max']
        
        elif self.type == 'string' and self.validation:
            if 'min_length' in self.validation:
                field_kwargs['min_length'] = self.validation['min_length']
            if 'max_length' in self.validation:
                field_kwargs['max_length'] = self.validation['max_length']
            if 'pattern' in self.validation:
                field_kwargs['regex'] = self.validation['pattern']
        
        elif self.type == 'categorical' and self.validation:
            if 'allowed_values' in self.validation:
                # Note: Pydantic enum validation would be better, but this is simpler
                field_kwargs['description'] += f" Allowed values: {self.validation['allowed_values']}"
        
        # Set default based on required status
        if not self.required:
            field_kwargs['default'] = None
        else:
            field_kwargs['default'] = ...  # Required field marker
        
        return Field(**field_kwargs)
    
    def should_normalize(self) -> bool:
        """Check if this field should be normalized during preprocessing."""
        return self.preprocessing.get('normalize', False)
    
    def should_encode(self) -> bool:
        """Check if this field should be encoded (categorical/boolean)."""
        return self.preprocessing.get('encode', False)


class SchemaManager:
    """Manages covariate schema loading and validation."""
    
    def __init__(self, schema_path: Optional[str] = None):
        self.schema_path = schema_path or self._get_default_schema_path()
        self.schema_data = None
        self.fields: Dict[str, CovariateField] = {}
        self.load_schema()
    
    def _get_default_schema_path(self) -> str:
        """Get default schema file path."""
        backend_dir = Path(__file__).parent.parent
        return str(backend_dir / "covariate_schema.json")
    
    def load_schema(self):
        """Load schema from JSON file."""
        try:
            with open(self.schema_path, 'r') as f:
                self.schema_data = json.load(f)
            
            # Parse covariate fields
            self.fields = {}
            for name, config in self.schema_data.get('covariates', {}).items():
                self.fields[name] = CovariateField(name, config)
            
            logger.info(f"Loaded schema with {len(self.fields)} covariate fields")
            
        except FileNotFoundError:
            logger.error(f"Schema file not found: {self.schema_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in schema file: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading schema: {e}")
            raise
    
    def get_required_fields(self) -> List[str]:
        """Get list of required field names."""
        return [name for name, field in self.fields.items() if field.required]
    
    def get_normalizable_fields(self) -> List[str]:
        """Get list of fields that should be normalized."""
        return [name for name, field in self.fields.items() if field.should_normalize()]
    
    def get_categorical_fields(self) -> List[str]:
        """Get list of categorical fields."""
        return [name for name, field in self.fields.items() if field.type == 'categorical']
    
    def get_boolean_fields(self) -> List[str]:
        """Get list of boolean fields."""
        return [name for name, field in self.fields.items() if field.type == 'boolean']
    
    def validate_covariates(self, covariates: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate covariates against schema.
        
        Args:
            covariates: Dictionary of covariate values
            
        Returns:
            Validated and type-converted covariates
            
        Raises:
            ValueError: If validation fails
        """
        errors = []
        validated = {}
        
        # Check required fields
        required_fields = self.get_required_fields()
        for field_name in required_fields:
            if field_name not in covariates:
                errors.append(f"Missing required field: {field_name}")
        
        # Validate each provided field
        for field_name, value in covariates.items():
            if field_name not in self.fields:
                errors.append(f"Unknown field: {field_name}")
                continue
            
            field = self.fields[field_name]
            
            # Skip validation for None values in optional fields
            if value is None and not field.required:
                continue
            
            try:
                # Type conversion and validation
                if field.type == 'numeric':
                    validated_value = float(value)
                    
                    # Range validation
                    if 'min' in field.validation and validated_value < field.validation['min']:
                        errors.append(f"Field {field_name} below minimum: {validated_value} < {field.validation['min']}")
                    if 'max' in field.validation and validated_value > field.validation['max']:
                        errors.append(f"Field {field_name} above maximum: {validated_value} > {field.validation['max']}")
                
                elif field.type == 'integer':
                    validated_value = int(value)
                    
                    # Range validation
                    if 'min' in field.validation and validated_value < field.validation['min']:
                        errors.append(f"Field {field_name} below minimum: {validated_value} < {field.validation['min']}")
                    if 'max' in field.validation and validated_value > field.validation['max']:
                        errors.append(f"Field {field_name} above maximum: {validated_value} > {field.validation['max']}")
                
                elif field.type == 'boolean':
                    if isinstance(value, bool):
                        validated_value = value
                    elif isinstance(value, str):
                        validated_value = value.lower() in ('true', '1', 'yes', 'on')
                    else:
                        validated_value = bool(value)
                
                elif field.type == 'categorical':
                    validated_value = str(value)
                    
                    # Allowed values validation
                    if 'allowed_values' in field.validation:
                        allowed = field.validation['allowed_values']
                        if validated_value not in allowed:
                            errors.append(f"Field {field_name} has invalid value: {validated_value} not in {allowed}")
                
                else:  # string or unknown
                    validated_value = str(value)
                
                validated[field_name] = validated_value
                
            except (ValueError, TypeError) as e:
                errors.append(f"Field {field_name} type conversion error: {e}")
        
        if errors:
            raise ValueError(f"Validation errors: {'; '.join(errors)}")
        
        return validated
    
    def create_pydantic_model(self) -> type:
        """
        Dynamically create a Pydantic model based on the schema.
        
        Returns:
            Pydantic model class
        """
        field_definitions = {
            'participant_id': (str, Field(description="Unique participant identifier"))
        }
        
        # Add covariate fields
        for name, field in self.fields.items():
            field_definitions[name] = (field.get_python_type(), field.get_pydantic_field())
        
        # Create the model class
        model_class = create_model('CovariatesSubmission', **field_definitions)
        
        return model_class
    
    def get_schema_info(self) -> Dict[str, Any]:
        """Get schema information for API documentation."""
        info = {
            'version': self.schema_data.get('version', 'unknown'),
            'description': self.schema_data.get('description', ''),
            'fields': {}
        }
        
        for name, field in self.fields.items():
            info['fields'][name] = {
                'type': field.type,
                'required': field.required,
                'description': field.description,
                'validation': field.validation,
                'preprocessing': field.preprocessing
            }
        
        return info


# Global schema manager instance
_schema_manager = None

def get_schema_manager() -> SchemaManager:
    """Get global schema manager instance."""
    global _schema_manager
    if _schema_manager is None:
        _schema_manager = SchemaManager()
    return _schema_manager

def reload_schema():
    """Reload the schema configuration."""
    global _schema_manager
    _schema_manager = SchemaManager()
    logger.info("Schema reloaded")
